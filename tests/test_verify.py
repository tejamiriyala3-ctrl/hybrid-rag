"""Citation verification: splitting claims, asking the judge, reading verdicts, the judge test."""

import json
import sys
from pathlib import Path

import openai
import pytest

from hybrid_rag.answer import DECLINE, Verification, split_claims, verify_answer
from hybrid_rag.answer import __main__ as answer_command
from hybrid_rag.answer.judge_test import load_cases, load_pairs, print_judge_test, run_judge_test
from hybrid_rag.answer.pipeline import Answer
from hybrid_rag.answer.verify import (
    JUDGE_SYSTEM,
    Claim,
    ClaimCheck,
    PairVerdict,
    build_judge_messages,
    format_verification,
    read_verdicts,
)
from hybrid_rag.llm import ChatChain, ChatError, ChatReply
from hybrid_rag.openrouter import BASE_URL
from hybrid_rag.retrieval import RerankedResult

# --- splitting an answer into claims ---


def claims_of(text, blocks=5):
    return [(c.statement, c.cited, c.invalid) for c in split_claims(text, blocks)]


def test_each_sentence_is_a_claim_with_its_citations():
    text = "HTTPX does not follow redirects by default [1]. You can enable it with `follow_redirects=True` [2][3]."
    assert claims_of(text) == [
        ("HTTPX does not follow redirects by default.", [1], []),
        ("You can enable it with `follow_redirects=True`.", [2, 3], []),
    ]


def test_list_items_are_separate_claims_and_markers_are_removed():
    text = "- The default is five seconds [1]\n- Pools have limits [2, 4]\n1. It can be changed [3]"
    assert [(c.cited) for c in split_claims(text, 5)] == [[1], [2, 4], [3]]
    assert [c.statement for c in split_claims(text, 5)][0] == "The default is five seconds"


def test_code_blocks_and_introductions_are_not_claims():
    text = "For example:\n```python\nx = data[1]\n```\nThis sends form data as the body [1]."
    assert claims_of(text) == [("This sends form data as the body.", [1], [])]


def test_the_decline_sentence_and_tiny_fragments_are_not_claims():
    assert claims_of(DECLINE) == []
    assert claims_of("Yes. Done.") == []


def test_a_citation_left_alone_after_a_full_stop_belongs_to_the_sentence_before():
    assert claims_of("It is five seconds. [1] It can change [2].") == [
        ("It is five seconds.", [1], []),
        ("It can change.", [2], []),
    ]


def test_an_abbreviation_does_not_end_a_sentence():
    assert claims_of("Use a client, e.g. httpx.Client() [1]. That is enough now [2].") == [
        ("Use a client, e.g. httpx.Client().", [1], []),
        ("That is enough now.", [2], []),
    ]


def test_brackets_inside_code_are_not_citations_and_a_sentence_without_any_is_an_uncited_claim():
    claims = split_claims("Read `r.history[0]` for the first redirect. Pools help [9] and [2].", 5)
    assert [(c.cited, c.invalid) for c in claims] == [([], []), ([2], [9])]
    assert claims[0].statement.startswith("Read `r.history[0]`")


# --- the judge's prompt and reply ---


def test_pairs_are_numbered_and_carry_the_claim_and_the_source_text():
    messages = build_judge_messages([("Five seconds.", "It is 5 seconds."), ("Ten.", "No number.")])
    assert messages[0] == {"role": "system", "content": JUDGE_SYSTEM}
    assert "Pair 1\nClaim: Five seconds.\nSource:\nIt is 5 seconds." in messages[1]["content"]
    assert "Pair 2\nClaim: Ten." in messages[1]["content"]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('[{"pair": 1, "verdict": "supported", "reason": "says so"}]', {1: ("supported", "says so")}),
        ('```json\n[{"pair": 2, "verdict": "Partial", "reason": ""}]\n```', {2: ("partial", "")}),
        ('Sure! [{"pair": 1, "verdict": "unsupported", "reason": "no"}] Hope that helps.', {1: ("unsupported", "no")}),
        ('[{"pair": 1, "verdict": "maybe"}, {"pair": "2", "verdict": "supported"}, 7]', {}),
        ('[{"pair": 1, "verdict": "supported"}, {"pair": 1, "verdict": "unsupported"}]', {1: ("supported", "")}),
        ("[]", {}),
        ("not json at all", None),
        ("[1, 2", None),
        ('{"pair": 1}', None),
    ],
)
def test_the_judge_reply_is_read_leniently(reply, expected):
    assert read_verdicts(reply) == expected


# --- what a verdict means ---


def check(cited, *verdicts):
    return ClaimCheck(Claim("text", cited, []), [PairVerdict(n, v) for n, v in zip(cited, verdicts)])


@pytest.mark.parametrize(
    ("cited", "verdicts", "status"),
    [
        ([], (), "uncited"),
        ([1, 2], ("unsupported", "supported"), "verified"),  # one supporting source is enough
        ([1, 2], ("partial", "unsupported"), "warning"),  # partly supported is a warning
        ([1], ("unsupported",), "unsupported"),
        ([1, 2], ("unsupported", None), "unjudged"),  # the unjudged one might have supported it
        ([1], (None,), "unjudged"),
    ],
)
def test_a_claim_is_verified_when_any_cited_source_supports_it(cited, verdicts, status):
    assert check(cited, *verdicts).status == status


# --- verifying an answer, with a pretend judge ---


def an_answer(text, chunks=("First chunk text.", "Second chunk text.", "Third chunk text."), declined=False):
    sources = [RerankedResult(i, 0.5, {"chunk_id": f"c{i}", "text": t}, before_rank=i) for i, t in enumerate(chunks, 1)]
    return Answer("q", text, declined, sources, [], [], ChatReply(text, "writer/model-20260101", 1))


class FakeJudge:
    """Answers each judge request from `replies` in order, and remembers what it was asked."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []
        self.avoided = None

    def avoiding(self, model, max_tokens=None):
        self.avoided = model
        self.max_tokens = max_tokens
        return self

    def __call__(self, messages):
        self.sent.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatReply(reply, "judge/model", 2)


def verdict_list(*verdicts):
    return json.dumps([{"pair": n, "verdict": v, "reason": f"because {n}"} for n, v in enumerate(verdicts, 1)])


def test_every_claim_is_judged_in_one_request_by_a_model_other_than_the_writer():
    answer = an_answer("It is five seconds [1]. Pools are limited [2][3]. Nothing cited here at all.")
    judge = FakeJudge(verdict_list("supported", "unsupported", "partial"))

    result = verify_answer(answer, judge)

    assert len(judge.sent) == 1 and judge.avoided == "writer/model-20260101"
    assert judge.max_tokens == 4000  # a judge may think first, so it is allowed a longer reply
    prompt = judge.sent[0][1]["content"]
    assert "Pair 3\nClaim: Pools are limited.\nSource:\nThird chunk text." in prompt
    assert [c.status for c in result.checks] == ["verified", "warning", "uncited"]
    assert result.checks[1].verdicts == [PairVerdict(2, "unsupported", "because 2"), PairVerdict(3, "partial", "because 3")]
    assert (result.count("verified"), result.count("warning"), result.count("uncited")) == (1, 1, 1)
    assert result.judge.model == "judge/model" and result.error is None


def test_a_declined_answer_and_an_answer_without_citations_ask_nothing():
    judge = FakeJudge()
    declined = verify_answer(an_answer(DECLINE, declined=True), judge)
    assert declined.checks == [] and "declined" in declined.note
    nothing_cited = verify_answer(an_answer("It is five seconds, said someone."), judge)
    assert [c.status for c in nothing_cited.checks] == ["uncited"] and judge.sent == []


def test_an_unreadable_reply_is_asked_for_once_more():
    judge = FakeJudge("I think it is fine.", verdict_list("supported"))
    result = verify_answer(an_answer("It is five seconds [1]."), judge)
    assert len(judge.sent) == 2 and "Reply with only the JSON list." in judge.sent[1][1]["content"]
    assert result.checks[0].status == "verified"


def test_a_judge_that_stays_unreadable_leaves_claims_unjudged_but_keeps_the_answer_checks():
    judge = FakeJudge("no", "still no")
    result = verify_answer(an_answer("It is five seconds [1]."), judge)
    assert result.checks[0].status == "unjudged" and "readable" in result.error


def test_a_judge_that_cannot_be_reached_is_reported_not_raised():
    judge = FakeJudge(ChatError("every key has used its daily limit"))
    result = verify_answer(an_answer("It is five seconds [1]."), judge)
    assert result.checks[0].status == "unjudged" and "daily limit" in result.error


def test_pairs_beyond_the_limit_are_left_unjudged_and_said_so():
    judge = FakeJudge(verdict_list("supported", "supported"))
    result = verify_answer(an_answer("One is true [1]. Two is true [2]. Three is true [3]."), judge, max_pairs=2)
    assert [c.status for c in result.checks] == ["verified", "verified", "unjudged"]
    assert "1 pairs were left unjudged" in result.note


def test_the_result_can_be_read_by_a_person():
    judge = FakeJudge(verdict_list("supported", "partial", "unsupported"))
    text = format_verification(verify_answer(an_answer("A is true [1]. B is true [2]. C is true [3]. D is true."), judge))
    assert "Verification (judged by judge/model):" in text
    assert "[verified] A is true." in text and "[WARNING (partly supported)] B is true." in text
    assert "[UNSUPPORTED] C is true." in text and "[no citation] D is true." in text
    assert "4 claims: 1 verified, 1 warnings, 1 unsupported, 1 uncited" in text
    assert "declined" in format_verification(Verification(note="the answer declined, so nothing"))


# --- a chain that avoids the writer ---


def chain_of(models):
    return ChatChain([openai.OpenAI(base_url=BASE_URL, api_key="k")], models)


def test_the_writer_is_moved_to_the_end_even_when_the_reported_name_has_a_version():
    chain = chain_of(["nvidia/big:free", "google/small:free", "openrouter/free"])
    assert chain.avoiding("nvidia/big-20261001").models == ["google/small:free", "openrouter/free", "nvidia/big:free"]
    assert chain.models == ["nvidia/big:free", "google/small:free", "openrouter/free"]  # unchanged
    assert chain.avoiding("someone/else").models == chain.models


def test_a_judge_chain_can_be_given_a_longer_reply_limit_without_changing_the_original():
    chain = chain_of(["a:free"])
    assert chain.max_tokens == 1000
    assert chain.avoiding("x", max_tokens=4000).max_tokens == 4000 and chain.max_tokens == 1000
    assert chain.avoiding("x").max_tokens == 1000


def test_the_judge_chain_shares_the_request_count_and_used_up_keys():
    chain = chain_of(["a:free", "b:free"])
    other = chain.avoiding("a")
    other._requests[0] += 3
    assert chain.requests == 3 and other.ring is chain.ring


# --- the commands ---


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["answer", *arguments])
    return answer_command.main()


def test_the_judge_test_pairs_have_a_known_mix_of_verdicts():
    pairs = load_pairs(Path("evaluation/judge_pairs.jsonl"))
    assert len(pairs) == 8
    assert sorted(p.expected for p in pairs) == ["partial"] + ["supported"] * 3 + ["unsupported"] * 4


def test_the_judge_test_counts_right_verdicts_and_wrongly_approved_claims(monkeypatch, capsys):
    pairs = load_pairs(Path("evaluation/judge_pairs.jsonl"))
    said = [p.expected for p in pairs]
    said[4] = "supported"  # j05 is wrong and approved
    said[0] = "unsupported"  # j01 is right but rejected
    chat = FakeJudge(verdict_list(*said))
    rows, reply = run_judge_test(pairs, chat)
    assert len(chat.sent) == 1  # all eight pairs in one request
    print_judge_test(rows, reply)
    output = capsys.readouterr().out
    assert "right verdict on 6 of 8 pairs" in output
    assert "approved a claim that is not fully supported: 1 (j05)" in output
    assert "rejected a claim that is supported: 1 (j01)" in output


def test_the_judge_test_command_makes_two_requests_one_for_pairs_and_one_for_completeness(monkeypatch, capsys):
    pairs = load_pairs(Path("evaluation/judge_pairs.jsonl"))
    marks = {"complete": ["addressed", "addressed"], "partial": ["addressed", "missing"], "none": ["missing", "missing"]}
    cases = load_cases(Path("evaluation/completeness_cases.jsonl"))
    reply = json.dumps([
        {"case": n, "parts": [{"part": f"part {i}", "status": s} for i, s in enumerate(marks[c.expected], 1)]}
        for n, c in enumerate(cases, 1)
    ])
    chat = FakeJudge(verdict_list(*[p.expected for p in pairs]), reply)
    chat.requests = 2
    monkeypatch.setattr(answer_command, "ChatChain", lambda: chat)
    assert run(monkeypatch, "--judge-test") == 0
    output = capsys.readouterr().out
    assert "right verdict on 8 of 8 pairs" in output and "right category on 4 of 4 cases" in output
    assert "2 free-model requests" in output and len(chat.sent) == 2

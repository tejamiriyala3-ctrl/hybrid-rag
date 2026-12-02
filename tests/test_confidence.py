"""Step 11: the completeness question, the three parts, the total and what is left out."""

import json
from pathlib import Path

import pytest

from hybrid_rag.answer import DECLINE, verify_answer
from hybrid_rag.answer.confidence import (
    Confidence,
    completeness_score,
    compute_confidence,
    format_confidence,
)
from hybrid_rag.answer.judge_test import (
    CompletenessRow,
    load_cases,
    print_completeness_test,
    run_completeness_test,
)
from hybrid_rag.answer.pipeline import Answer
from hybrid_rag.answer.verify import (
    JUDGE_SYSTEM,
    JUDGE_SYSTEM_FULL,
    PartCheck,
    Verification,
    build_judge_messages,
    format_verification,
    read_judgement,
    read_parts,
)
from hybrid_rag.llm import ChatError, ChatReply
from hybrid_rag.retrieval import RerankedResult

# --- completeness marks ---


def test_completeness_counts_partial_as_half():
    assert completeness_score([("a", "addressed"), ("b", "addressed")]) == 1.0
    assert completeness_score([("a", "addressed"), ("b", "partial")]) == 0.75
    assert completeness_score([("a", "missing")]) == 0.0


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        ([{"part": "x", "status": "Addressed"}], [("x", "addressed")]),
        ([{"part": "x", "status": "partly"}, {"part": "y", "status": "not addressed"}], [("x", "partial"), ("y", "missing")]),
        ([{"part": "x", "status": "maybe"}, {"status": "addressed"}, 5], None),
        ([], None),
        ("nope", None),
    ],
)
def test_the_parts_of_a_question_are_read_leniently(items, expected):
    assert read_parts(items) == expected


# --- the judge's combined reply ---


def test_a_reply_with_pairs_and_parts_is_read():
    reply = json.dumps({
        "pairs": [{"pair": 1, "verdict": "supported", "reason": "yes"}],
        "parts": [{"part": "the default", "status": "addressed"}],
    })
    found = read_judgement("Here you go:\n```json\n" + reply + "\n```")
    assert found.verdicts == {1: ("supported", "yes")} and found.parts == [("the default", "addressed")]


def test_the_old_plain_list_of_verdicts_still_works_and_has_no_parts():
    found = read_judgement('[{"pair": 1, "verdict": "partial", "reason": ""}]')
    assert found.verdicts == {1: ("partial", "")} and found.parts is None


def test_an_object_with_only_parts_is_read_and_garbage_is_not():
    found = read_judgement('{"pairs": [], "parts": [{"part": "x", "status": "missing"}]}')
    assert found.verdicts == {} and found.parts == [("x", "missing")]
    assert read_judgement("no json") is None


def test_the_completeness_request_carries_the_question_and_the_answer():
    messages = build_judge_messages([("A claim.", "A source.")], "How long?", "Five seconds [1].")
    assert messages[0]["content"] == JUDGE_SYSTEM_FULL != JUDGE_SYSTEM
    assert messages[1]["content"].startswith("Question: How long?\n\nAnswer:\nFive seconds [1].\n\nPair 1")
    assert "There are no pairs to check." in build_judge_messages([], "q", "a")[1]["content"]
    assert build_judge_messages([("c", "s")])[0]["content"] == JUDGE_SYSTEM  # without a question: as in Step 10


# --- verifying with completeness ---


def an_answer(text, question="How long, and can it change?", declined=False, scores=(0.8, 0.3, 0.2)):
    sources = [
        RerankedResult(i, score, {"chunk_id": f"c{i}", "text": f"Chunk {i} text."}, before_rank=i)
        for i, score in enumerate(scores, 1)
    ]
    return Answer(question, text, declined, sources, [], [], ChatReply(text, "writer/model", 1))


class FakeJudge:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def __call__(self, messages):
        self.sent.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatReply(reply, "judge/model", 2)


def combined(verdicts, parts):
    return json.dumps({
        "pairs": [{"pair": n, "verdict": v, "reason": ""} for n, v in enumerate(verdicts, 1)],
        "parts": [{"part": f"part {n}", "status": s} for n, s in enumerate(parts, 1)],
    })


def test_one_request_judges_the_citations_and_the_completeness():
    judge = FakeJudge(combined(["supported"], ["addressed", "missing"]))
    result = verify_answer(an_answer("It is five seconds [1]."), judge, completeness=True)
    assert len(judge.sent) == 1 and "Question: How long, and can it change?" in judge.sent[0][1]["content"]
    assert result.checks[0].status == "verified"
    assert result.parts == [PartCheck("part 1", "addressed"), PartCheck("part 2", "missing")]


def test_completeness_is_asked_even_when_nothing_is_cited_and_not_otherwise():
    judge = FakeJudge(combined([], ["partial"]))
    result = verify_answer(an_answer("It is five seconds, I think."), judge, completeness=True)
    assert len(judge.sent) == 1 and result.parts == [PartCheck("part 1", "partial")]
    quiet = FakeJudge()
    verify_answer(an_answer("It is five seconds, I think."), quiet)  # Step 10 behaviour: nothing to judge
    assert quiet.sent == []


def test_a_reply_without_parts_is_asked_for_once_more_and_the_better_reply_is_kept():
    plain = json.dumps([{"pair": 1, "verdict": "supported", "reason": ""}])
    judge = FakeJudge(plain, combined(["supported"], ["addressed"]))
    result = verify_answer(an_answer("It is five seconds [1]."), judge, completeness=True)
    assert len(judge.sent) == 2 and "JSON object" in judge.sent[1][1]["content"]
    assert result.parts == [PartCheck("part 1", "addressed")]


def test_if_the_second_reply_is_no_better_the_verdicts_are_kept_and_parts_stay_unknown():
    plain = json.dumps([{"pair": 1, "verdict": "supported", "reason": ""}])
    result = verify_answer(an_answer("It is five seconds [1]."), FakeJudge(plain, "garbage"), completeness=True)
    assert result.checks[0].status == "verified" and result.parts is None and result.completeness_asked
    assert "the judge did not say" in format_verification(result)


def test_a_declined_answer_is_not_asked_about_completeness():
    judge = FakeJudge()
    result = verify_answer(an_answer(DECLINE, declined=True), judge, completeness=True)
    assert judge.sent == [] and "declined" in result.note


# --- the three parts and the total ---


def verified(*statuses, parts=None, error=None):
    from hybrid_rag.answer.verify import Claim, ClaimCheck, PairVerdict

    verdict = {"verified": "supported", "warning": "partial", "unsupported": "unsupported"}
    checks = [
        ClaimCheck(Claim("c", [] if s == "uncited" else [1], []),
                   [] if s in ("uncited", "unjudged") else [PairVerdict(1, verdict[s])]
                   if s != "unjudged" else [PairVerdict(1, None)])
        for s in statuses
    ]
    return Verification(checks, ChatReply("x", "judge/model", 1), error, None,
                        [PartCheck(t, s) for t, s in parts] if parts else None, True)


def test_the_total_is_the_weighted_average_and_the_weakest_part_is_named():
    answer = an_answer("x")  # the best chunk scores 0.8
    result = compute_confidence(answer, verified("verified", "unsupported", parts=[("a", "addressed")]))
    assert (result.retrieval, result.coverage, result.completeness) == (0.8, 0.5, 1.0)
    assert result.total == pytest.approx(0.4 * 0.8 + 0.4 * 0.5 + 0.2 * 1.0)
    assert (result.weakest, result.incomplete, result.notes) == ("coverage", False, [])
    assert result.details["coverage"] == "1 of 2 claims verified (1 unsupported)"


def test_warnings_and_uncited_claims_do_not_count_as_verified_but_are_shown():
    result = compute_confidence(an_answer("x"), verified("verified", "warning", "uncited", parts=[("a", "addressed")]))
    assert result.coverage == pytest.approx(1 / 3)
    assert result.details["coverage"] == "1 of 3 claims verified (1 warning, 1 uncited)"


def test_an_unknown_part_is_left_out_not_counted_as_zero():
    result = compute_confidence(an_answer("x"), verified("verified"))  # the judge gave no parts
    assert result.completeness is None and result.incomplete
    assert result.total == pytest.approx((0.4 * 0.8 + 0.4 * 1.0) / 0.8)  # the other two, rescaled
    assert any("answer completeness" in n for n in result.notes)


def test_a_failed_judge_leaves_only_retrieval_and_marks_the_total_incomplete():
    result = compute_confidence(an_answer("x"), verified("verified", error="limits used"))
    assert (result.coverage, result.completeness) == (None, None)
    assert result.total == pytest.approx(0.8) and result.incomplete
    assert "limits used" in result.details["coverage"]


def test_claims_that_were_not_judged_are_left_out_of_coverage_and_flagged():
    result = compute_confidence(an_answer("x"), verified("verified", "unjudged", parts=[("a", "addressed")]))
    assert result.coverage == 1.0 and result.incomplete
    assert any("1 claims were not judged" in n for n in result.notes)


def test_no_verification_gives_retrieval_only():
    result = compute_confidence(an_answer("x"), None)
    assert (result.total, result.incomplete, result.weakest) == (pytest.approx(0.8), True, "retrieval")


def test_a_declined_answer_has_no_total_but_keeps_its_retrieval_confidence():
    result = compute_confidence(an_answer(DECLINE, declined=True, scores=(0.256,)), Verification(note="declined"))
    assert (result.total, result.weakest, result.incomplete) == (None, None, False)
    assert result.retrieval == 0.256 and "no total" in result.notes[0]


def test_the_score_is_kept_between_0_and_1():
    assert compute_confidence(an_answer("x", scores=(1.4,)), None).retrieval == 1.0


def test_the_confidence_is_readable_and_says_it_is_not_a_probability():
    result = compute_confidence(an_answer("x"), verified("verified", "unsupported", parts=[("a", "addressed")]))
    text = format_confidence(result)
    assert text.startswith("Confidence: 0.72\n") and "weakest part: citation coverage (0.50)" in text
    assert "retrieval confidence      0.80   the best chunk's relevance score" in text
    assert "not the chance that the answer is right" in text
    assert "(incomplete)" in format_confidence(compute_confidence(an_answer("x"), None))
    assert format_confidence(Confidence(0.2, None, None, None, None, False)).startswith("Confidence: no total")


# --- measuring the judge's completeness marks ---


def test_the_completeness_cases_cover_complete_partial_and_none():
    cases = load_cases(Path("evaluation/completeness_cases.jsonl"))
    assert [c.expected for c in cases] == ["complete", "partial", "partial", "none"]


def reply_for(*statuses_per_case):
    return json.dumps([
        {"case": n, "parts": [{"part": f"p{i}", "status": s} for i, s in enumerate(statuses, 1)]}
        for n, statuses in enumerate(statuses_per_case, 1)
    ])


def test_the_completeness_test_scores_the_marks_in_one_request(capsys):
    cases = load_cases(Path("evaluation/completeness_cases.jsonl"))
    judge = FakeJudge(reply_for(["addressed", "addressed"], ["addressed", "missing"], ["addressed", "addressed"], ["missing", "missing"]))
    rows, reply = run_completeness_test(cases, judge)
    assert len(judge.sent) == 1 and "Case 4\nQuestion:" in judge.sent[0][1]["content"]
    assert [r.got for r in rows] == ["complete", "partial", "complete", "none"]  # case k3 is judged too generously
    print_completeness_test(rows, reply)
    output = capsys.readouterr().out
    assert "right category on 3 of 4 cases" in output and output.count("<- differs") == 1


def test_an_unreadable_completeness_reply_is_asked_for_once_more_then_reported():
    cases = load_cases(Path("evaluation/completeness_cases.jsonl"))[:1]
    judge = FakeJudge("no", reply_for(["addressed"]))
    rows, _ = run_completeness_test(cases, judge)
    assert len(judge.sent) == 2 and rows[0].got == "complete"
    with pytest.raises(ChatError, match="readable"):
        run_completeness_test(cases, FakeJudge("no", "still no"))


def test_a_case_the_judge_skipped_has_no_category():
    cases = load_cases(Path("evaluation/completeness_cases.jsonl"))[:2]
    rows, _ = run_completeness_test(cases, FakeJudge(reply_for(["addressed"])))
    assert [r.got for r in rows] == ["complete", None]
    assert isinstance(rows[1], CompletenessRow)

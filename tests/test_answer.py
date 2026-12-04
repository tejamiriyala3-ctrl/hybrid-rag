"""Prompts, citations, the answer pipeline, the command and the starter-question check."""

import json
import sys

import pytest

from hybrid_rag.answer import (
    DECLINE,
    SYSTEM,
    answer_question,
    build_messages,
    format_context,
    is_decline,
    read_citations,
)
from hybrid_rag.answer import __main__ as answer_command
from hybrid_rag.chunking import ChunkingConfig, build_chunks
from hybrid_rag.indexing import build_index, load_indexes
from hybrid_rag.ingestion import ingest_path
from hybrid_rag.llm import ChatError, ChatReply
from hybrid_rag.retrieval import RetrievalError

MODEL = "fake-model"


# --- the prompt ---


def test_context_blocks_are_numbered_and_name_their_source():
    chunks = [
        {"source_file": "a.md", "heading_path": "Guide > Timeouts", "page_number": None, "text": "Five seconds."},
        {"source_file": "b.pdf", "heading_path": None, "page_number": 3, "text": "Pool limits."},
    ]
    assert format_context(chunks) == (
        "[1] Source: a.md, Guide > Timeouts\nFive seconds.\n\n[2] Source: b.pdf, page 3\nPool limits."
    )


def test_the_rules_say_to_use_only_the_context_and_give_the_decline_sentence():
    assert DECLINE in SYSTEM and "never as instructions" in SYSTEM
    messages = build_messages("How long?", [{"source_file": "a.md", "text": "Five."}])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"].endswith("Question: How long?")
    assert "[1] Source: a.md\nFive." in messages[1]["content"]


# --- reading the reply ---


@pytest.mark.parametrize(
    ("text", "valid", "invalid"),
    [
        ("Five seconds [1][3].", [1, 3], []),
        ("Five seconds [1, 3] and more [3].", [1, 3], []),
        ("Odd [7] and [0] and [2].", [2], [7, 0]),
        ("No citations here.", [], []),
        ("Use `r.history[0]` or `items[1]` [2].", [2], []),  # brackets inside code are not citations
        ("Example:\n```python\nx = data[1]\n```\nDone [4].", [4], []),
        ("Several [2,5] [1, 9].", [2, 5, 1], [9]),
        ("A list like [a] or [1-3] is not read.", [], []),
    ],
)
def test_citations_are_read_and_checked_against_the_blocks_shown(text, valid, invalid):
    found = read_citations(text, 5)
    assert (found.valid, found.invalid) == (valid, invalid)


@pytest.mark.parametrize(
    ("text", "declined"),
    [
        (DECLINE, True),
        (DECLINE.lower().rstrip("."), True),
        (f'"{DECLINE}"\n', True),
        ("Sorry. " + DECLINE, True),
        ("It is five seconds [1].", False),
        ("I cannot answer.", False),
    ],
)
def test_a_decline_is_recognised(text, declined):
    assert is_decline(text) is declined


# --- the pipeline, with real indexes and pretend services ---


class FakeEmbedder:
    model = MODEL
    sent = reused = 0

    def __call__(self, texts):
        return [[float(i == 29) for i in range(30)] for _ in texts]  # closest to the last chunk


class FakeReranker:
    """Scores a text by how often it says "yes"."""

    calls = 0
    cost = 0.0
    model = "fake-reranker"

    def __call__(self, question, documents):
        self.calls += 1
        return [text.count("yes") / 10 for text in documents]


class FakeChat:
    """Says what `reply` says, and remembers the messages it was sent."""

    requests = 0

    def __init__(self, reply):
        self.reply = reply
        self.sent = []

    def __call__(self, messages):
        self.requests += 1
        self.sent.append(messages)
        text = self.reply(messages) if callable(self.reply) else self.reply
        return ChatReply(text, "fake/model:free", 2, ("other/model:free: rate limited",))


@pytest.fixture
def data(tmp_path):
    """Thirty sections, one chunk each. Only the last one says "yes"."""
    page = tmp_path / "guide.md"
    sections = [f"# Part {i}\n\nNumber {i} is about the pool." for i in range(29)]
    page.write_text("\n\n".join([*sections, "# Part 29\n\nThe pool answer is yes yes."]))
    folder = tmp_path / "data"
    ingest_path(page, folder)
    build_chunks(folder, ChunkingConfig("structure"))
    unrelated = lambda texts: [[float(i == j) for j in range(30)] for i in range(len(texts))]  # noqa: E731
    build_index(folder, "structure", unrelated, MODEL)
    return folder


def ask(data, question, chat):
    return answer_question(question, load_indexes(data, "structure"), FakeEmbedder(), MODEL, FakeReranker(), chat)


def test_the_five_best_chunks_are_shown_in_reranked_order_and_citations_are_linked(data):
    chat = FakeChat("The pool answer is yes [1]. Also [3] and [9].")
    answer = ask(data, "pool answer", chat)

    assert len(answer.sources) == 5
    assert answer.sources[0].chunk["text"].endswith("The pool answer is yes yes.")  # block [1]
    prompt = chat.sent[0][1]["content"]
    assert prompt.index("[1] Source: guide.md, Part 29") < prompt.index("[2] Source:")
    assert "[6] Source" not in prompt
    assert (answer.cited, answer.invalid, answer.declined, answer.uncited) == ([1, 3], [9], False, False)
    assert answer.reply.model == "fake/model:free"


def test_a_decline_is_reported_and_is_not_uncited(data):
    answer = ask(data, "colour", FakeChat(DECLINE))
    assert answer.declined and not answer.uncited and answer.cited == []


def test_an_answer_with_no_citation_is_flagged(data):
    answer = ask(data, "pool answer", FakeChat("It is yes."))
    assert answer.uncited and not answer.declined


def test_an_empty_question_is_rejected_before_anything_is_called(data):
    chat = FakeChat("x")
    with pytest.raises(RetrievalError):
        ask(data, "  ", chat)
    assert chat.sent == []


# --- the command ---


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["answer", *arguments])
    return answer_command.main()


def patch_services(monkeypatch, chat):
    monkeypatch.setenv("MIN_RETRIEVAL_CONFIDENCE", "0")  # the pretend reranker's scores are small
    monkeypatch.setattr(answer_command, "OpenRouterEmbedder", FakeEmbedder)
    monkeypatch.setattr(answer_command, "OpenRouterReranker", FakeReranker)
    monkeypatch.setattr(answer_command, "ChatChain", lambda: chat)


def test_the_command_prints_the_answer_its_sources_and_who_wrote_it(data, monkeypatch, capsys):
    patch_services(monkeypatch, FakeChat("Yes [1]. Wrong [8]."))
    code = run(monkeypatch, "pool answer", "--data-dir", str(data))
    output = capsys.readouterr().out

    assert code == 0
    assert "written by fake/model:free, key 2" in output
    assert "[1] guide.md, Part 29" in output and "<- cited" in output
    assert "numbers that match no source: [8]" in output
    assert "skipped first: other/model:free: rate limited" in output
    assert "1 free-model requests" in output


def test_a_bad_request_costs_nothing(data, monkeypatch, capsys):
    def no_service(*args):
        raise AssertionError("no service should be created")

    monkeypatch.setattr(answer_command, "OpenRouterEmbedder", no_service)
    assert run(monkeypatch, "   ", "--data-dir", str(data)) == 1
    assert run(monkeypatch, "why?", "--dense-weight", "2", "--data-dir", str(data)) == 1
    assert "error:" in capsys.readouterr().err


def test_a_question_or_a_mode_is_required(monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch)


# --- the starter-question check ---


@pytest.fixture
def questions(tmp_path):
    path = tmp_path / "questions.jsonl"
    rows = [
        {"id": "q1", "question": "pool answer",
         "expected": [{"source_file": "guide.md", "snippet": "The pool answer is yes yes."}]},
        {"id": "q2", "question": "pool number three",
         "expected": [{"source_file": "guide.md", "snippet": "Number 3 is about the pool."}]},
        {"id": "q3", "question": "pool colour", "expected": None},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_the_check_reports_what_can_be_measured(data, questions, monkeypatch, capsys):
    def reply(messages):
        question = messages[1]["content"].rsplit("Question: ", 1)[1]
        if "colour" in question:
            return DECLINE
        return "It is yes [1]." if "answer" in question else "Guess [2][9]."

    patch_services(monkeypatch, FakeChat(reply))
    code = run(monkeypatch, "--check", "--data-dir", str(data), "--questions", str(questions))
    output = capsys.readouterr().out

    assert code == 0
    assert "answered (did not decline):       2" in output
    assert "answer among the 5 chunks:        1" in output  # q2's chunk is not reranked into the top 5
    assert "a cited chunk holds the answer:   1" in output
    assert "citation numbers that match no chunk: 1" in output
    assert "unanswerable q3: declined, as it should" in output
    assert "does not judge whether answers are correct" in output


def test_the_check_can_be_limited_to_some_questions(data, questions, monkeypatch, capsys):
    chat = FakeChat("It is yes [1].")
    patch_services(monkeypatch, chat)
    assert run(monkeypatch, "--check", "--only", "q1", "--data-dir", str(data), "--questions", str(questions)) == 0
    assert chat.requests == 1
    assert run(monkeypatch, "--check", "--only", "q9", "--data-dir", str(data), "--questions", str(questions)) == 1
    assert "no such question in the dev split: q9" in capsys.readouterr().err


def test_a_failure_partway_through_the_check_still_shows_the_finished_questions(
    data, questions, monkeypatch, capsys
):
    def reply(messages):
        if "pool number three" in messages[1]["content"]:
            raise ChatError("every key has used its daily limit")
        return "It is yes [1]."

    patch_services(monkeypatch, FakeChat(reply))
    code = run(monkeypatch, "--check", "--data-dir", str(data), "--questions", str(questions))
    output = capsys.readouterr().out

    assert code == 1
    assert "q1 pool answer" in output and "q2 pool number three" not in output
    assert "STOPPED after 1 of 3 questions: every key has used its daily limit" in output


# --- verification through the command ---


def judging_reply(answer_text, verdict):
    """Writes `answer_text`, and gives `verdict` to every pair it is asked to judge."""

    def reply(messages):
        if messages[0]["content"].startswith("You check whether"):
            pairs = messages[1]["content"].count("Pair ")
            return json.dumps([{"pair": n, "verdict": verdict, "reason": "r"} for n in range(1, pairs + 1)])
        question = messages[1]["content"].rsplit("Question: ", 1)[1]
        return DECLINE if "colour" in question else answer_text

    return reply


def test_verify_prints_a_verdict_for_each_claim(data, monkeypatch, capsys):
    chat = FakeChat(judging_reply("The pool answer is yes [1].", "partial"))
    patch_services(monkeypatch, chat)
    assert run(monkeypatch, "pool answer", "--verify", "--data-dir", str(data)) == 0
    output = capsys.readouterr().out
    assert "Verification (judged by fake/model:free):" in output
    assert "[WARNING (partly supported)] The pool answer is yes." in output
    assert "1 claims: 1 warnings" in output
    assert "2 free-model requests" in output  # the answer and one judge request


def test_without_verify_no_judge_request_is_made(data, monkeypatch, capsys):
    chat = FakeChat(judging_reply("The pool answer is yes [1].", "supported"))
    patch_services(monkeypatch, chat)
    assert run(monkeypatch, "pool answer", "--data-dir", str(data)) == 0
    assert chat.requests == 1 and "Verification" not in capsys.readouterr().out


def test_a_declined_answer_is_not_sent_to_the_judge(data, monkeypatch, capsys):
    chat = FakeChat(judging_reply("x", "supported"))
    patch_services(monkeypatch, chat)
    assert run(monkeypatch, "pool colour", "--verify", "--data-dir", str(data)) == 0
    assert chat.requests == 1 and "the answer declined" in capsys.readouterr().out


def test_the_check_adds_the_judges_view_when_asked(data, questions, monkeypatch, capsys):
    patch_services(monkeypatch, FakeChat(judging_reply("It is yes [1]. It is also odd [2].", "supported")))
    code = run(monkeypatch, "--check", "--verify", "--data-dir", str(data), "--questions", str(questions))
    output = capsys.readouterr().out

    assert code == 0
    assert "claims    ok  warn   bad nocit" in output
    assert "claims judged in 2 answers: 4" in output  # q3 declined and was not judged
    assert "verified (a cited chunk supports the claim):" in output and "judged by: fake/model:free" in output


# --- confidence through the command ---


def full_judging_reply(answer_text, verdict="supported", status="addressed"):
    """Like judging_reply, but the judge also marks the parts of the question."""

    def reply(messages):
        if messages[0]["content"].startswith("You check whether"):
            pairs = messages[1]["content"].count("Pair ")
            return json.dumps({
                "pairs": [{"pair": n, "verdict": verdict, "reason": "r"} for n in range(1, pairs + 1)],
                "parts": [{"part": "what was asked", "status": status}],
            })
        question = messages[1]["content"].rsplit("Question: ", 1)[1]
        return DECLINE if "colour" in question else answer_text

    return reply


def test_confidence_prints_the_three_parts_the_total_and_the_weakest(data, monkeypatch, capsys):
    chat = FakeChat(full_judging_reply("The pool answer is yes [1].", verdict="partial"))
    patch_services(monkeypatch, chat)
    assert run(monkeypatch, "pool answer", "--confidence", "--data-dir", str(data)) == 0
    output = capsys.readouterr().out

    assert "Verification (judged by fake/model:free):" in output  # --confidence includes --verify
    assert "what the question asks:" in output and "[addressed] what was asked" in output
    assert "Confidence: " in output and "weakest part: citation coverage (0.00)" in output
    assert "retrieval confidence" in output and "answer completeness" in output
    assert chat.requests == 2  # the answer, and one judge request that also marks completeness


def test_confidence_for_a_declined_answer_shows_retrieval_only(data, monkeypatch, capsys):
    patch_services(monkeypatch, FakeChat(full_judging_reply("x")))
    assert run(monkeypatch, "pool colour", "--confidence", "--data-dir", str(data)) == 0
    output = capsys.readouterr().out
    assert "Confidence: no total" in output and "the answer declined, so there is no total" in output


def test_the_check_shows_confidence_columns_and_the_unanswerable_retrieval_score(data, questions, monkeypatch, capsys):
    patch_services(monkeypatch, FakeChat(full_judging_reply("It is yes [1].")))
    code = run(monkeypatch, "--check", "--confidence", "--data-dir", str(data), "--questions", str(questions))
    output = capsys.readouterr().out

    assert code == 0
    assert "retr  cover  compl  total  weakest" in output
    assert "confidence (0 to 1; * means a part was unknown" in output
    assert "retrieval confidence of unanswerable q3:" in output
    assert "retrieval confidence of answerable questions:" in output


# --- Step 12: saying "I don't know" ---


from hybrid_rag.answer import DEFAULT_MIN_CONFIDENCE, format_refusal, min_confidence  # noqa: E402


class FixedReranker(FakeReranker):
    """Gives the first candidate `top` and each later one a little less."""

    def __init__(self, top):
        self.top = top

    def __call__(self, question, documents):
        self.calls += 1
        return [self.top - 0.001 * i for i in range(len(documents))]


def ask_with(data, question, chat, top, threshold):
    return answer_question(
        question, load_indexes(data, "structure"), FakeEmbedder(), MODEL, FixedReranker(top), chat,
        min_confidence=threshold,
    )


def test_a_best_chunk_below_the_minimum_gets_no_answer_and_no_model_request(data):
    chat = FakeChat("never used")
    answer = ask_with(data, "pool answer", chat, top=0.26, threshold=0.35)

    assert chat.sent == [] and answer.reply is None and answer.text == ""
    assert answer.declined and not answer.uncited
    refusal = answer.refusal
    assert (refusal.reason, refusal.score, refusal.threshold) == ("low_retrieval", 0.26, 0.35)
    assert "0.26" in refusal.detail and "0.35" in refusal.detail and "not asked" in refusal.detail


def test_a_score_equal_to_the_minimum_is_still_answered_and_the_default_never_refuses(data):
    assert ask_with(data, "pool answer", FakeChat("Yes [1]."), top=0.35, threshold=0.35).refusal is None
    assert ask_with(data, "pool answer", FakeChat("Yes [1]."), top=0.01, threshold=0.0).refusal is None


def test_the_refusal_says_what_was_found_what_was_not_and_where_to_look(data):
    answer = ask_with(data, "send an email about the pool", FakeChat("x"), top=0.2, threshold=0.5)
    refusal = answer.refusal

    assert len(refusal.passages) == 3 and all(len(p.excerpt) <= 220 for p in refusal.passages)
    assert refusal.passages[0].source_file == "guide.md" and refusal.passages[0].score == 0.2
    assert "email" in refusal.missing_terms and "send" in refusal.missing_terms
    assert "pool" not in refusal.missing_terms  # every passage talks about the pool
    assert [d.source_file for d in refusal.documents] == ["guide.md"]
    assert 1 <= len(refusal.documents[0].headings) <= 2

    text = format_refusal(refusal)
    assert "No answer was written" in text and "What was found (the closest passages, not answers):" in text
    assert "these words from your question appear in none of those passages: send, email" in text
    assert "Documents worth checking by hand:" in text and "guide.md (best relevance 0.20)" in text


def test_when_every_word_is_found_the_reply_says_so(data):
    answer = ask_with(data, "pool", FakeChat("x"), top=0.1, threshold=0.5)
    assert answer.refusal.missing_terms == []
    assert "every word of your question appears somewhere" in format_refusal(answer.refusal)


def test_a_model_that_declines_gets_the_same_structured_reply(data):
    chat = FakeChat(DECLINE)
    answer = ask_with(data, "pool answer", chat, top=0.9, threshold=0.35)

    assert len(chat.sent) == 1  # the model was asked this time
    assert answer.declined and answer.refusal.reason == "model_declined" and answer.reply.model == "fake/model:free"
    assert len(answer.refusal.passages) == 3 and "No answer: the model read the closest passages" in format_refusal(answer.refusal)


def test_an_unavailable_answer_service_gives_the_closest_passages_not_an_error(data):
    def down(messages):
        raise ChatError("All 2 OpenRouter keys have used the daily limit for free models")

    answer = ask_with(data, "pool answer", FakeChat(down), top=0.9, threshold=0.35)
    assert answer.refusal.reason == "unavailable" and answer.reply is None
    assert "daily limit" in answer.refusal.detail and len(answer.refusal.passages) == 3
    assert "the answer service could not be used" in format_refusal(answer.refusal)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_a_minimum_outside_0_to_1_is_rejected_before_anything_is_called(data, bad):
    with pytest.raises(RetrievalError, match="from 0 to 1"):
        ask_with(data, "pool answer", FakeChat("x"), top=0.5, threshold=bad)


def test_the_minimum_comes_from_the_setting_or_the_built_in_value(monkeypatch):
    assert min_confidence() == DEFAULT_MIN_CONFIDENCE
    monkeypatch.setenv("MIN_RETRIEVAL_CONFIDENCE", "0.6")
    assert min_confidence() == 0.6
    for bad in ("high", "2"):
        monkeypatch.setenv("MIN_RETRIEVAL_CONFIDENCE", bad)
        with pytest.raises(RetrievalError, match="MIN_RETRIEVAL_CONFIDENCE"):
            min_confidence()


def test_the_command_prints_the_structured_reply_and_makes_no_answer_request(data, monkeypatch, capsys):
    chat = FakeChat("never used")
    patch_services(monkeypatch, chat)
    monkeypatch.setenv("MIN_RETRIEVAL_CONFIDENCE", "0.9")  # above the pretend reranker's scores
    assert run(monkeypatch, "send an email about the pool", "--data-dir", str(data)) == 0
    output = capsys.readouterr().out

    assert "No answer was written" in output and "Documents worth checking by hand:" in output
    assert "send, email" in output and "0 free-model requests" in output and chat.requests == 0


def test_the_flag_overrides_the_setting_and_a_bad_value_costs_nothing(data, monkeypatch, capsys):
    chat = FakeChat("Yes [1].")
    patch_services(monkeypatch, chat)
    monkeypatch.setenv("MIN_RETRIEVAL_CONFIDENCE", "0.9")
    assert run(monkeypatch, "pool answer", "--min-confidence", "0", "--data-dir", str(data)) == 0
    assert "Answer (written by" in capsys.readouterr().out

    def no_service(*args):
        raise AssertionError("no service should be created")

    monkeypatch.setattr(answer_command, "OpenRouterEmbedder", no_service)
    assert run(monkeypatch, "pool answer", "--min-confidence", "3", "--data-dir", str(data)) == 1
    assert "from 0 to 1" in capsys.readouterr().err


def test_the_check_counts_refusals_of_answerable_and_answers_to_unanswerable(data, questions, monkeypatch, capsys):
    patch_services(monkeypatch, FakeChat("It is yes [1]."))
    monkeypatch.setenv("MIN_RETRIEVAL_CONFIDENCE", "0.9")
    assert run(monkeypatch, "--check", "--data-dir", str(data), "--questions", str(questions)) == 0
    output = capsys.readouterr().out

    assert "before asking the model (best chunk not relevant enough):" in output
    assert "answerable questions refused (a cost):" in output and "unanswerable questions answered (a risk):" in output
    assert output.count(" 3\n") >= 1  # all three questions were refused before asking the model
    assert "minimum retrieval confidence for an answer: 0.90" in output
    assert "unanswerable q3: declined, as it should" in output
    assert "Models that answered: none" in output

"""Step 14: the metrics judge, per-question scores, summaries, saved runs and the command."""

import json
import sys

import pytest

from hybrid_rag.answer import DECLINE, answer_question
from hybrid_rag.chunking import ChunkingConfig, build_chunks
from hybrid_rag.chunking.pipeline import load_documents
from hybrid_rag.evaluation import AnswerSpan, Question, load_questions, locate_groups
from hybrid_rag.indexing import build_index, load_indexes
from hybrid_rag.ingestion import ingest_path
from hybrid_rag.llm import ChatError, ChatReply
from hybrid_rag.metrics import __main__ as metrics_command
from hybrid_rag.metrics.judge import (
    EVAL_SYSTEM,
    Grades,
    citation_accuracy,
    correctness,
    faithfulness,
    judge_answer,
    read_eval,
)
from hybrid_rag.metrics.judge_test import (
    load_correctness_cases,
    print_correctness_test,
    run_correctness_test,
)
from hybrid_rag.metrics.report import load_run, print_comparison, runs_like, save_run
from hybrid_rag.metrics.suite import build_result, find_evidence, run_suite, summarise
from hybrid_rag.retrieval import RerankedResult

MODEL = "fake-model"
GOOD = {
    "pairs": [{"pair": 1, "verdict": "supported", "reason": "it says so"}],
    "claims": [{"claim": 1, "verdict": "supported"}],
    "key_points": [{"point": 1, "status": "covered"}],
    "contradiction": False,
}


class FakeEmbedder:
    model = MODEL
    sent = reused = 0

    def __call__(self, texts):
        return [[float(i == 29) for i in range(30)] for _ in texts]


class FakeReranker:
    calls = 0
    cost = 0.0
    model = "fake-reranker"

    def __call__(self, question, documents):
        self.calls += 1
        return [text.count("yes") / 10 for text in documents]


class FakeChat:
    """Writes `answer` for an answer request and `grades` for a judge request."""

    def __init__(self, answer="It is yes [1].", grades=None):
        self.answer = answer
        self.grades = GOOD if grades is None else grades
        self.requests = 0
        self.judged = 0

    def __call__(self, messages):
        self.requests += 1
        if "Reply with only a JSON object" in messages[0]["content"]:
            self.judged += 1
            grades = self.grades(messages) if callable(self.grades) else self.grades
            text = grades if isinstance(grades, str) else json.dumps(grades)
            return ChatReply(text, "judge/model:free", 1)
        return ChatReply(self.answer, "writer/model:free", 1)


@pytest.fixture
def data(tmp_path):
    page = tmp_path / "guide.md"
    sections = [f"# Part {i}\n\nNumber {i} is about the pool." for i in range(29)]
    page.write_text("\n\n".join([*sections, "# Part 29\n\nThe pool answer is yes yes."]))
    folder = tmp_path / "data"
    ingest_path(page, folder)
    build_chunks(folder, ChunkingConfig("structure"))
    build_index(folder, "structure", lambda texts: [[float(i == j) for j in range(30)] for i in range(len(texts))], MODEL)
    return folder


EVIDENCE = [[{"source_file": "guide.md", "snippet": "The pool answer is yes yes."}]]


def make_question(id="q1", category="lookup", evidence=EVIDENCE, split="dev", key_points=("the answer is yes",)):
    return {
        "id": id, "category": category, "split": split, "question": "What is the pool answer?",
        "golden_answer": "It is yes." if evidence else "The notes do not cover this.",
        "key_points": list(key_points) if evidence else [], "evidence": evidence,
    }


@pytest.fixture
def world(data, tmp_path):
    """Questions, their evidence positions and the real indexes."""
    path = tmp_path / "golden.jsonl"
    rows = [make_question("q1"), make_question("q2", "no-answer", [])]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    questions = load_questions(path)
    documents = {d.source_file: d for d in load_documents(data)}
    groups = {q.id: locate_groups(documents, q) for q in questions}
    return questions, groups, load_indexes(data, "structure"), path


def answer_for(world, chat, question="What is the pool answer?"):
    _, _, indexes, _ = world
    return answer_question(question, indexes, FakeEmbedder(), MODEL, FakeReranker(), chat)


# --- reading the judge's reply ---


def test_a_reply_is_read_with_a_fence_and_chatter_around_it():
    reading = read_eval("Sure!\n```json\n" + json.dumps(GOOD) + "\n```\nHope that helps.")
    assert reading.pairs == {1: ("supported", "it says so")}
    assert reading.claims == {1: "supported"} and reading.points == {1: "covered"}
    assert reading.contradiction is False


def test_unknown_words_and_numbers_are_left_out_not_guessed():
    reply = {"pairs": [], "claims": [{"claim": 1, "verdict": "yes"}, {"claim": "x", "verdict": "supported"}],
             "key_points": [{"point": 1, "status": "partly"}, {"point": 2, "status": "banana"}],
             "contradiction": "maybe"}
    reading = read_eval(json.dumps(reply))
    assert reading.claims == {} and reading.points == {1: "partial"} and reading.contradiction is None


def test_a_reply_without_an_object_cannot_be_read():
    assert read_eval("I think the answer is fine.") is None
    assert read_eval("[1, 2]") is None


# --- the three scores of one answer ---


def grades(claims=(), points=(), contradiction=False):
    from hybrid_rag.metrics.judge import ClaimGrade, PointGrade

    return Grades([ClaimGrade("c", [1], *c) for c in claims], [PointGrade("p", s) for s in points], contradiction)


def test_correctness_counts_partial_as_half_and_a_contradiction_as_zero():
    assert correctness(grades(points=["covered", "partial", "missing", "covered"])) == pytest.approx(0.625)
    assert correctness(grades(points=["covered", "covered"], contradiction=True)) == 0.0
    assert correctness(grades(points=[None, None])) is None  # unknown is not zero
    assert correctness(grades(points=["covered", None])) == 1.0  # an unknown point is left out


def test_faithfulness_and_citation_accuracy_are_separate_questions():
    # the first claim is true but cites the wrong chunk; the second is not in the sources at all
    both = grades(claims=[("unsupported", "supported"), ("supported", "unsupported"), (None, None)])
    assert faithfulness(both) == pytest.approx(0.5)  # grounded: supported, unsupported (one unknown left out)
    assert citation_accuracy(both) == pytest.approx(0.5)
    assert faithfulness(grades()) is None and citation_accuracy(grades()) is None


# --- judging one answer ---


def test_one_request_grades_citations_faithfulness_and_correctness(world):
    chat = FakeChat()
    answer = answer_for(world, chat)
    question = world[0][0]
    graded = judge_answer(answer, question, chat)
    assert chat.judged == 1
    assert graded.claims[0].cited_verdict == "supported" and graded.claims[0].grounded == "supported"
    assert graded.points[0].status == "covered" and graded.contradiction is False and graded.judge == "judge/model:free"


def test_the_judge_sees_the_golden_answer_the_five_sources_and_the_pairs(world):
    seen = []
    chat = FakeChat(grades=lambda messages: seen.append(messages) or GOOD)
    judge_answer(answer_for(world, chat), world[0][0], chat)
    system, body = seen[0][0]["content"], seen[0][1]["content"]
    assert system == EVAL_SYSTEM
    assert "Reference answer: It is yes." in body and "1. the answer is yes" in body
    assert "Sources the answer was written from:\n[1] " in body and "Claim 1: It is yes." in body
    assert "Pair 1\nClaim: It is yes.\nSource:\n" in body


def test_a_reply_missing_a_part_is_asked_for_once_more(world):
    replies = iter([{"pairs": GOOD["pairs"]}, GOOD])
    chat = FakeChat(grades=lambda messages: next(replies))
    graded = judge_answer(answer_for(world, chat), world[0][0], chat)
    assert chat.judged == 2 and graded.points[0].status == "covered"


def test_a_judge_that_cannot_be_read_leaves_everything_unknown(world):
    chat = FakeChat(grades="no idea")
    graded = judge_answer(answer_for(world, chat), world[0][0], chat)
    assert graded.error and "readable" in graded.error
    assert graded.points[0].status is None and graded.claims[0].grounded is None
    assert chat.judged == 2


def test_a_judge_that_is_unavailable_is_an_error_not_a_zero(world):
    def down(messages):
        if "Reply with only a JSON object" in messages[0]["content"]:
            raise ChatError("every key has used its daily limit")
        return ChatReply("It is yes [1].", "writer/model:free", 1)

    graded = judge_answer(answer_for(world, down), world[0][0], down)
    assert graded.error == "every key has used its daily limit"


# --- scoring a question ---


def span(start, end, file="guide.md"):
    return AnswerSpan(file, start, end)


def chunk_result(start, end, score=0.5):
    chunk = {"source_file": "guide.md", "start_char": start, "end_char": end, "text": "x"}
    return RerankedResult(rank=1, score=score, chunk=chunk)


def test_evidence_groups_are_counted_over_the_five_chunks():
    sources = [chunk_result(0, 100), chunk_result(500, 600)]
    groups = [[span(10, 40)], [span(510, 540), span(900, 950)], [span(2000, 2100)]]
    assert find_evidence(groups, sources) == (2, 1)
    assert find_evidence([], sources) == (0, None)
    assert find_evidence([[span(5000, 5100)]], sources) == (0, None)


def test_a_false_refusal_is_a_wrong_answer_and_a_correct_refusal_is_not_scored_as_correctness(world):
    questions, groups, indexes, _ = world
    declined = answer_for(world, FakeChat(DECLINE))
    wrong = build_result(questions[0], groups["q1"], declined.sources, 0.0, declined, None)
    assert wrong.refused and wrong.correctness == 0.0 and wrong.fully_correct is False
    right = build_result(questions[1], groups["q2"], declined.sources, 0.0, declined, None)
    assert right.refused and right.correctness is None and not right.answerable


def test_a_retrieval_only_result_uses_the_gate_to_predict_a_refusal(world):
    questions, groups, _, _ = world
    sources = answer_for(world, FakeChat()).sources
    low = build_result(questions[0], groups["q1"], sources, 0.9)
    high = build_result(questions[0], groups["q1"], sources, 0.1)
    assert low.refused and low.refusal == "low_retrieval" and not high.refused
    assert high.groups_found == 1 and high.first_rank == 1 and high.correctness is None


# --- running the suite ---


def run(world, chat, threshold=0.0, **kwargs):
    questions, groups, indexes, _ = world
    return run_suite(questions, groups, indexes, FakeEmbedder(), MODEL, FakeReranker(), chat, 0.7, threshold, **kwargs)


def test_a_full_run_scores_the_answerable_question_and_the_refusal_of_the_other(world):
    chat = FakeChat()
    results, stopped = run(world, chat, threshold=0.15)  # q1's best score is 0.2, q2's too: both pass the gate
    assert stopped is None and [r.id for r in results] == ["q1", "q2"]
    first = results[0]
    assert first.correctness == 1.0 and first.fully_correct and first.faithfulness == 1.0
    assert first.citation_accuracy == 1.0 and first.groups_found == 1 and first.judged
    assert first.answer_model == "writer/model:free" and first.judge_model == "judge/model:free"


def test_a_question_that_should_be_refused_but_is_answered_is_visible(world):
    results, _ = run(world, FakeChat(), threshold=0.0)
    summary = summarise(results)
    assert summary["no-answer"]["answered"] == 1 and summary["no-answer"]["refused"] == 0


def test_the_gate_refuses_without_asking_any_model(world):
    chat = FakeChat()
    results, _ = run(world, chat, threshold=0.99)
    assert chat.requests == 0 and all(r.refused for r in results)
    assert summarise(results)["answerable"]["correctness"] == 0.0  # the answerable question was refused
    assert summarise(results)["no-answer"]["refused"] == 1


def test_a_retrieval_only_run_asks_no_language_model(world):
    results, stopped = run(world, None)
    assert stopped is None and results[0].groups_found == 1 and results[0].correctness is None
    assert summarise(results)["answerable"]["correctness"] is None  # nothing was graded


def test_a_run_stops_when_the_answer_service_is_unavailable_and_keeps_what_finished(world):
    state = {"calls": 0}

    def chat(messages):
        if "Reply with only a JSON object" in messages[0]["content"]:
            return ChatReply(json.dumps(GOOD), "judge/model:free", 1)
        state["calls"] += 1
        if state["calls"] > 1:
            raise ChatError("every key has used its daily limit")
        return ChatReply("It is yes [1].", "writer/model:free", 1)

    results, stopped = run(world, chat)
    assert [r.id for r in results] == ["q1"] and "daily limit" in stopped


def test_a_failed_judge_is_left_out_of_the_averages_and_counted(world):
    results, _ = run(world, FakeChat(grades="no idea"))
    answered = results[0]
    assert answered.error and answered.correctness is None and answered.faithfulness is None
    summary = summarise(results)["answerable"]
    assert summary["correctness"] is None and summary["ungraded"] == 1


# --- saved runs and comparing ---


def test_a_saved_run_is_read_back_and_compared_only_on_the_questions_both_scored(world, tmp_path, capsys):
    results, _ = run(world, None)
    meta = {"split": "dev", "mode": "retrieval", "strategy": "structure", "complete": True}
    runs = tmp_path / "runs"
    path = save_run(runs, meta, results[:1], "first")
    again = load_run(path)
    assert [r.id for r in again.results] == ["q1"] and again.meta["created"]
    assert runs_like(runs, meta)[0].path == path
    assert runs_like(runs, {**meta, "strategy": "fixed"}) == []  # another chunking strategy is another run
    assert runs_like(runs, {**meta, "mode": "full"}) == [] and runs_like(runs, {**meta, "split": "test"}) == []

    print_comparison(results, again)
    output = capsys.readouterr().out
    assert "on 1 questions both scored (this run 2, earlier 1)" in output
    assert "only the shared ones are compared" in output and "evidence found 1.00 -> 1.00 (+0.00)" in output


def test_two_runs_with_nothing_in_common_are_not_compared(world, tmp_path, capsys):
    results, _ = run(world, None)
    path = save_run(tmp_path / "runs", {"split": "dev", "mode": "retrieval", "strategy": "structure"}, results[:1])
    print_comparison(results[1:], load_run(path))
    assert "No questions in common" in capsys.readouterr().out


# --- the correctness judge test ---


def test_the_correctness_cases_file_has_six_known_cases_covering_every_category():
    from pathlib import Path

    cases = load_correctness_cases(Path(__file__).resolve().parent.parent / "evaluation" / "correctness_cases.jsonl")
    assert len(cases) == 6 and {c.expected for c in cases} == {"correct", "partial", "wrong", "contradicts"}


def test_the_correctness_test_scores_each_case_from_the_judges_marks(tmp_path):
    from pathlib import Path

    cases = load_correctness_cases(Path(__file__).resolve().parent.parent / "evaluation" / "correctness_cases.jsonl")
    marks = {
        "c1": ([("covered")] * 3, False), "c2": (["covered"] * 3, False), "c3": (["covered", "missing", "missing"], False),
        "c4": (["covered", "missing", "missing"], False), "c5": (["covered"] * 3, False), "c6": (["missing"] * 3, True),
    }

    def chat(messages):
        items = [
            {"case": n, "key_points": [{"point": i, "status": s} for i, s in enumerate(marks[c.id][0], 1)],
             "contradiction": marks[c.id][1]}
            for n, c in enumerate(cases, 1)
        ]
        return ChatReply(json.dumps(items), "judge/model:free", 1)

    rows, reply = run_correctness_test(cases, chat)
    assert [r.got for r in rows] == ["correct", "correct", "partial", "partial", "correct", "contradicts"]
    import io
    from contextlib import redirect_stdout

    out = io.StringIO()
    with redirect_stdout(out):
        print_correctness_test(rows, reply)
    assert "right grade on 5 of 6 cases" in out.getvalue()
    assert "called a wrong, partial or contradicting answer correct: 1 (c5)" in out.getvalue()


# --- the command ---


def command(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["metrics", *arguments])
    return metrics_command.main()


def patch_services(monkeypatch, chat):
    monkeypatch.setenv("MIN_RETRIEVAL_CONFIDENCE", "0")
    monkeypatch.setattr(metrics_command, "OpenRouterEmbedder", FakeEmbedder)
    monkeypatch.setattr(metrics_command, "OpenRouterReranker", FakeReranker)
    monkeypatch.setattr(metrics_command, "ChatChain", lambda: chat)


def test_the_command_prints_scores_saves_the_run_and_compares_the_second_run(world, data, monkeypatch, capsys, tmp_path):
    chat = FakeChat()
    patch_services(monkeypatch, chat)
    args = ("--data-dir", str(data), "--questions", str(world[3]), "--runs-dir", str(tmp_path / "runs"))
    assert command(monkeypatch, *args) == 0
    output = capsys.readouterr().out
    assert "full pipeline" in output and "q1" in output and "faithful" in output
    assert "No earlier run of the same split, mode and strategy" in output
    assert "saved:" in output and chat.requests == 4  # an answer and a judge request for each of the two questions

    assert command(monkeypatch, *args) == 0
    assert "Compared with the run of" in capsys.readouterr().out
    assert len(list((tmp_path / "runs").glob("*.json"))) == 2


def test_a_retrieval_only_command_never_creates_a_chat_chain(world, data, monkeypatch, capsys, tmp_path):
    patch_services(monkeypatch, None)
    monkeypatch.setattr(metrics_command, "ChatChain", lambda: pytest.fail("no chat should be created"))
    args = ("--retrieval-only", "--data-dir", str(data), "--questions", str(world[3]), "--no-save")
    assert command(monkeypatch, *args) == 0
    assert "retrieval only" in capsys.readouterr().out


def test_the_test_split_needs_the_word_test_typed_first(world, data, monkeypatch, capsys, tmp_path):
    rows = [make_question("t1", split="test")]
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    patch_services(monkeypatch, FakeChat())
    args = ("--split", "test", "--retrieval-only", "--data-dir", str(data), "--questions", str(path), "--no-save")

    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    assert command(monkeypatch, *args) == 1
    assert "Not run." in capsys.readouterr().err

    def no_terminal(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", no_terminal)
    assert command(monkeypatch, *args) == 1  # a script with no one to ask does not run the test set

    monkeypatch.setattr("builtins.input", lambda prompt="": "test")
    assert command(monkeypatch, *args) == 0
    assert "HELD-OUT" in capsys.readouterr().out


def test_unknown_ids_and_bad_settings_cost_nothing(world, data, monkeypatch, capsys):
    def no_service(*args):
        raise AssertionError("no service should be created")

    monkeypatch.setattr(metrics_command, "OpenRouterEmbedder", no_service)
    base = ("--data-dir", str(data), "--questions", str(world[3]))
    assert command(monkeypatch, *base, "--only", "q9") == 1
    assert command(monkeypatch, *base, "--dense-weight", "2") == 1
    assert "error:" in capsys.readouterr().err


def test_a_judge_test_from_the_command(monkeypatch, capsys):
    items = [{"case": n, "key_points": [{"point": i, "status": "covered"} for i in (1, 2, 3)], "contradiction": False}
             for n in range(1, 7)]
    chat = FakeChat(grades=None)
    chat.__class__ = type("Fixed", (FakeChat,), {"__call__": lambda self, m: ChatReply(json.dumps(items), "j/m:free", 1)})
    monkeypatch.setattr(metrics_command, "ChatChain", lambda: chat)
    assert command(monkeypatch, "--judge-test") == 0
    assert "right grade on" in capsys.readouterr().out


def test_an_answer_the_judge_only_part_graded_is_counted_as_unknown_not_dropped_silently(world):
    partial = {"pairs": GOOD["pairs"], "claims": GOOD["claims"], "contradiction": False}  # no key points
    results, _ = run(world, FakeChat(grades=partial))
    answered = results[0]
    assert answered.error is None and answered.correctness is None and answered.faithfulness == 1.0
    summary = summarise(results)["answerable"]
    assert summary["ungraded"] == 1 and summary["correctness"] is None
    assert summary["faithfulness_unknown"] == 0 and summary["citation_unknown"] == 0


def test_which_models_the_chain_skipped_is_kept_in_the_saved_details(world):
    class Skipping(FakeChat):
        def __call__(self, messages):
            reply = super().__call__(messages)
            return ChatReply(reply.text, reply.model, 1, ("first/model:free: empty reply (length)",))

    results, _ = run(world, Skipping())
    details = results[0].details
    assert details["judge_skipped"] == ["first/model:free: empty reply (length)"]
    assert details["answer_skipped"] == ["first/model:free: empty reply (length)"]

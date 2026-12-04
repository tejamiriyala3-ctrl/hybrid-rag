"""The golden question file: new fields, evidence groups, the checker and the dev/test split."""

import json
import sys
from pathlib import Path

import pytest

from hybrid_rag.chunking import ChunkingConfig, build_chunks
from hybrid_rag.chunking.document import build_document
from hybrid_rag.chunking.pipeline import load_documents
from hybrid_rag.evaluation import (
    CATEGORIES,
    held_out_notice,
    load_questions,
    locate,
    locate_groups,
    select,
)
from hybrid_rag.evaluation import __main__ as evaluation_command
from hybrid_rag.evaluation import golden
from hybrid_rag.evaluation.golden import PLAN_TEST, PLAN_TOTAL, format_question, load_chunks, validate
from hybrid_rag.indexing import build_index
from hybrid_rag.ingestion import ingest_path

ROOT = Path(__file__).resolve().parent.parent


def record(page, text):
    return {"doc_id": "d1", "source_file": "notes.pdf", "section_heading": None, "heading_path": None,
            "page_number": page, "text": text}


DOCUMENT = build_document([
    record(1, "Gradient descent updates the weights in small steps. The learning rate sets the step size."),
    record(2, "Squared loss punishes large errors heavily. It is sensitive to outliers."),
    record(3, "Logistic regression has no closed form solution, so training uses gradient descent."),
])
DOCUMENTS = {"notes.pdf": DOCUMENT}


def row(id, category="lookup", split="dev", snippet="sets the step size", **extra):
    base = {"id": id, "category": category, "split": split, "question": f"question {id}?",
            "golden_answer": "an answer", "key_points": ["a point"],
            "expected": [{"source_file": "notes.pdf", "snippet": snippet}]}
    if category == "no-answer":
        base.update(expected=None, key_points=[])
    return {**base, **extra}


def write(tmp_path, rows):
    path = tmp_path / "golden.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# --- reading the file ---


def test_the_old_form_still_loads_with_defaults(tmp_path):
    path = write(tmp_path, [
        {"id": "a", "question": "q?", "expected": [{"source_file": "notes.pdf", "snippet": "sets the step size"}]},
        {"id": "b", "question": "q2?", "expected": None},
    ])
    a, b = load_questions(path)
    assert (a.category, a.split, a.key_points, len(a.evidence)) == ("lookup", "dev", (), 1)
    assert (b.category, b.expected, b.evidence) == ("no-answer", None, ())


def test_evidence_groups_are_all_required_and_expected_is_all_of_them_flattened(tmp_path):
    multi = row("m", "multi-hop", expected=None, evidence=[
        [{"source_file": "notes.pdf", "snippet": "sets the step size"}],
        [{"source_file": "notes.pdf", "snippet": "sensitive to outliers"},
         {"source_file": "notes.pdf", "snippet": "punishes large errors heavily"}],
    ])
    (question,) = load_questions(write(tmp_path, [multi]))
    assert len(question.evidence) == 2 and len(question.expected) == 3
    groups = locate_groups(DOCUMENTS, question)
    assert [len(g) for g in groups] == [1, 2]
    assert len(locate(DOCUMENTS, question)) == 3  # the plain ranking reports see every piece


def test_a_wrong_category_or_split_is_rejected_with_the_question_id(tmp_path):
    with pytest.raises(ValueError, match="x: category"):
        load_questions(write(tmp_path, [row("x", category="tricky")]))
    with pytest.raises(ValueError, match="y: split"):
        load_questions(write(tmp_path, [row("y", split="train")]))


def test_a_snippet_that_is_missing_or_repeated_is_reported(tmp_path):
    (missing,) = load_questions(write(tmp_path, [row("a", snippet="not in the text")]))
    with pytest.raises(ValueError, match="exactly once"):
        locate_groups(DOCUMENTS, missing)
    twice = build_document([record(1, "the same words. the same words.")])
    (repeated,) = load_questions(write(tmp_path, [row("b", snippet="the same words")]))
    with pytest.raises(ValueError, match="found it 2 times"):
        locate_groups({"notes.pdf": twice}, repeated)


def test_select_picks_one_split_or_all(tmp_path):
    questions = load_questions(write(tmp_path, [row("a"), row("b", split="test"), row("c")]))
    assert [q.id for q in select(questions, "dev")] == ["a", "c"]
    assert [q.id for q in select(questions, "test")] == ["b"]
    assert len(select(questions, "all")) == 3


def test_the_held_out_reminder_appears_for_test_and_all_only():
    assert held_out_notice("dev") is None
    assert "Do not tune" in held_out_notice("test") and held_out_notice("all")


# --- the checker ---


def checked(tmp_path, rows, **options):
    return validate(load_questions(write(tmp_path, rows)), DOCUMENTS, plan=False, **options)


def test_a_sound_small_set_has_no_problems(tmp_path):
    rows = [row("a"), row("n", "no-answer", golden_answer="The documents do not cover this.")]
    assert checked(tmp_path, rows).problems == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"golden_answer": " "}, "no golden answer"),
        ({"key_points": []}, "no key points"),
        ({"snippet": "absent words"}, "exactly once"),
    ],
)
def test_missing_pieces_are_named(tmp_path, changes, message):
    report = checked(tmp_path, [row("a", **changes)])
    assert any(message in p for p in report.problems)


def test_duplicate_ids_and_questions_are_found(tmp_path):
    report = checked(tmp_path, [row("a"), row("a")])
    assert any("used twice" in p for p in report.problems) and any("same question" in p for p in report.problems)


def test_a_no_answer_question_must_have_no_evidence(tmp_path):
    report = checked(tmp_path, [row("n", "no-answer", expected=[{"source_file": "notes.pdf", "snippet": "sets the step size"}])])
    assert any("no evidence" in p for p in report.problems)


def test_multi_hop_needs_two_groups_on_different_pages(tmp_path):
    one_group = row("m1", "multi-hop")
    same_page = row("m2", "multi-hop", expected=None, evidence=[
        [{"source_file": "notes.pdf", "snippet": "sets the step size"}],
        [{"source_file": "notes.pdf", "snippet": "updates the weights in small steps"}]])
    ok = row("m3", "multi-hop", expected=None, evidence=[
        [{"source_file": "notes.pdf", "snippet": "sets the step size"}],
        [{"source_file": "notes.pdf", "snippet": "sensitive to outliers"}]])
    report = checked(tmp_path, [one_group, same_page, ok])
    assert any(p.startswith("m1") and "2 evidence groups" in p for p in report.problems)
    assert any(p.startswith("m2") and "2 different pages" in p for p in report.problems)
    assert not any(p.startswith("m3") for p in report.problems)


def test_an_ambiguous_question_needs_a_group_for_each_reading(tmp_path):
    report = checked(tmp_path, [row("amb", "ambiguous")])
    assert any("at least 2 evidence groups" in p for p in report.problems)


def test_the_pages_holding_evidence_are_counted(tmp_path):
    report = checked(tmp_path, [row("a"), row("b", snippet="sensitive to outliers")])
    assert report.pages == {"notes.pdf": {1, 2}}
    assert "notes.pdf: 2 of 3 pages" in golden.format_report(report, DOCUMENTS)


def test_the_planned_counts_are_checked_when_asked(tmp_path):
    report = validate(load_questions(write(tmp_path, [row("a")])), DOCUMENTS, plan=True)
    assert any(p.startswith("lookup: 1 questions, the plan has 32") for p in report.problems)
    assert any("test questions, the plan has" in p for p in report.problems)
    assert sum(PLAN_TOTAL.values()) == 60 and sum(PLAN_TEST.values()) == 20


def test_evidence_that_no_chunk_can_hold_is_found(tmp_path):
    chunks = {"fixed": [{"source_file": "notes.pdf", "start_char": 0, "end_char": 5}]}
    report = checked(tmp_path, [row("a")], chunks=chunks)
    assert any("no fixed chunk holds half" in p for p in report.problems)


def test_a_question_prints_readably():
    (question,) = load_questions_from_rows([row("a", tags=["misspelt-source"])])
    text = format_question(question)
    assert text.startswith("a  [lookup, dev]  tags: misspelt-source") and "Q: question a?" in text
    assert '- a point' in text and 'notes.pdf: "sets the step size"' in text


def load_questions_from_rows(rows):
    path = Path(__file__).parent / "_golden_tmp.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    try:
        return load_questions(path)
    finally:
        path.unlink()


# --- the command: dev and test are run separately ---


@pytest.fixture
def data(tmp_path):
    page = tmp_path / "notes.md"
    sections = [f"# Part {i}\n\nNumber {i} is about the pool." for i in range(29)]
    page.write_text("\n\n".join([*sections, "# Part 29\n\nThe pool answer is yes yes."]))
    folder = tmp_path / "data"
    ingest_path(page, folder)
    build_chunks(folder, ChunkingConfig("structure"))
    build_index(folder, "structure", lambda texts: [[float(i == j) for j in range(30)] for i in range(len(texts))], "fake-model")
    return folder


def run_evaluation(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["evaluation", *arguments])
    return evaluation_command.main()


def test_the_evaluation_runs_the_dev_split_by_default_and_test_only_when_asked(data, tmp_path, monkeypatch, capsys):
    snippet = "The pool answer is yes yes."
    rows = [
        {"id": "d1", "split": "dev", "question": "pool answer",
         "expected": [{"source_file": "notes.md", "snippet": snippet}]},
        {"id": "t1", "split": "test", "question": "pool answer again",
         "expected": [{"source_file": "notes.md", "snippet": snippet}]},
    ]
    questions = write(tmp_path, rows)
    arguments = ("--search", "keyword", "--strategy", "structure", "--data-dir", str(data), "--questions", str(questions))

    assert run_evaluation(monkeypatch, *arguments) == 0
    output = capsys.readouterr().out
    assert "questions: 1 (dev split)" in output and "d1 " in output and "t1 " not in output
    assert "HELD-OUT" not in output

    assert run_evaluation(monkeypatch, *arguments, "--split", "test") == 0
    output = capsys.readouterr().out
    assert "questions: 1 (test split)" in output and "t1 " in output and "d1 " not in output
    assert "HELD-OUT test questions are included. Do not tune" in output

    assert run_evaluation(monkeypatch, *arguments, "--split", "all") == 0
    output = capsys.readouterr().out
    assert "questions: 2 (all split)" in output and "HELD-OUT" in output


def test_an_empty_split_is_an_error(data, tmp_path, monkeypatch, capsys):
    only_dev = write(tmp_path, [{"id": "d1", "split": "dev", "question": "q?", "expected": None}])
    code = run_evaluation(monkeypatch, "--search", "keyword", "--strategy", "structure", "--data-dir", str(data),
                          "--questions", str(only_dev), "--split", "test")
    assert code == 1 and "has no 'test' questions" in capsys.readouterr().err


# --- the real file (skipped where the private documents are not present) ---


def test_the_real_golden_file_is_sound():
    questions_path = ROOT / "evaluation" / "golden.jsonl"
    if not questions_path.exists() or not (ROOT / "data" / "processed").exists():
        pytest.skip("the golden questions or the indexed documents are not present")
    documents = {d.source_file: d for d in load_documents(ROOT / "data")}
    report = validate(load_questions(questions_path), documents, load_chunks(ROOT / "data"))
    assert report.problems == []
    assert set(CATEGORIES) == {c for c, _ in report.counts}

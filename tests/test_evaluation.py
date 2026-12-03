"""Are answers located and hits counted correctly, and is the question file valid?"""

from pathlib import Path

import pytest

from hybrid_rag.chunking.document import build_document
from hybrid_rag.chunking.pipeline import load_documents
from hybrid_rag.evaluation import (
    AnswerSpan,
    Question,
    first_hit_rank,
    is_hit,
    load_questions,
    locate,
    summarise,
)
from hybrid_rag.ingestion import ingest_path
from hybrid_rag.retrieval import Result

ROOT = Path(__file__).resolve().parent.parent
TEXT = "Intro line.\nRequests stop after\nfive seconds. The end. The end."


def documents():
    record = {
        "doc_id": "abc", "source_file": "doc.md", "section_heading": None,
        "heading_path": None, "page_number": None, "text": TEXT,
    }
    return {"doc.md": build_document([record])}


def asking(*expected):
    return Question("q", "?", expected)


def chunk(start, end, source="doc.md"):
    return {"chunk_id": f"{start}", "source_file": source, "start_char": start, "end_char": end}


def test_a_snippet_is_found_even_across_a_line_break():
    (span,) = locate(documents(), asking(("doc.md", "stop after five seconds.")))
    assert TEXT[span.start : span.end] == "stop after\nfive seconds."


@pytest.mark.parametrize(
    "expected",
    [("doc.md", "not there"), ("doc.md", "The end."), ("missing.md", "Intro line.")],
)
def test_a_snippet_must_occur_exactly_once_in_a_loaded_file(expected):
    with pytest.raises(ValueError):
        locate(documents(), asking(expected))


@pytest.mark.parametrize(
    ("start", "end", "hit"),
    [(0, 100, True), (15, 40, True), (0, 20, True), (0, 19, False), (30, 50, False), (50, 90, False)],
)
def test_a_hit_needs_at_least_half_of_the_snippet(start, end, hit):
    span = AnswerSpan("doc.md", 10, 30)
    assert is_hit(chunk(start, end), span) is hit


def test_the_same_position_in_another_file_is_not_a_hit():
    assert not is_hit(chunk(0, 100, "other.md"), AnswerSpan("doc.md", 10, 30))


def test_the_first_rank_with_any_accepted_answer_counts():
    results = [
        Result(1, 0.9, chunk(500, 600)),
        Result(2, 0.8, chunk(0, 40, "second.md")),
        Result(3, 0.7, chunk(0, 40)),
    ]
    spans = [AnswerSpan("doc.md", 10, 30), AnswerSpan("second.md", 10, 30)]

    assert first_hit_rank(results, spans) == 2
    assert first_hit_rank(results[:1], spans) is None


def test_the_summary_counts_cutoffs_and_averages_reciprocal_ranks():
    summary = summarise([1, 2, 7, None])
    assert (summary["top 1"], summary["top 5"], summary["top 10"]) == (1, 2, 3)
    assert summary["MRR"] == pytest.approx((1 + 1 / 2 + 1 / 7) / 4)


def test_a_rank_below_ten_counts_for_the_top_twenty_but_not_for_the_mrr():
    summary = summarise([1, 15])
    assert (summary["top 10"], summary["top 20"]) == (1, 2)
    assert summary["MRR"] == pytest.approx(0.5)


def test_every_starter_answer_is_found_exactly_once_in_the_sample_documents(tmp_path):
    ingest_path(ROOT / "sample_corpus" / "docs", tmp_path)
    loaded = {d.source_file: d for d in load_documents(tmp_path)}
    questions = load_questions(ROOT / "evaluation" / "starter_questions.jsonl")

    assert len({q.id for q in questions}) == len(questions)
    assert sum(q.expected is None for q in questions) == 7  # q11 to q17 have no answer in the documents
    for question in questions:
        assert len(locate(loaded, question)) == len(question.expected or ())

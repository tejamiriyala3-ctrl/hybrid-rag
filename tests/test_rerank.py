"""Are candidates reordered by relevance, and do the command and report use it properly?"""

import json
import sys

import pytest

from hybrid_rag.chunking import ChunkingConfig, build_chunks
from hybrid_rag.evaluation import __main__ as evaluation_command
from hybrid_rag.indexing import build_index
from hybrid_rag.ingestion import ingest_path
from hybrid_rag.retrieval import Result, RetrievalError, rerank
from hybrid_rag.retrieval import __main__ as search_command

MODEL = "fake-model"


def candidates(*texts, path=None):
    return [
        Result(rank, 1.0 / rank, {"chunk_id": f"id{rank}", "text": text, "heading_path": path})
        for rank, text in enumerate(texts, 1)
    ]


class FakeReranker:
    """Scores a text by how often it says "yes", and remembers what it was sent."""

    def __init__(self):
        self.sent = []
        self.calls = self.tokens = 0
        self.cost = 0.0
        self.model = "fake-reranker"

    def __call__(self, question, documents):
        self.sent.append((question, documents))
        self.calls += 1
        return [text.count("yes") / 10 for text in documents]


def test_candidates_are_reordered_and_remember_where_they_were():
    results = rerank("q", candidates("no", "yes", "yes yes"), FakeReranker())

    assert [r.chunk_id for r in results] == ["id3", "id2", "id1"]
    assert [(r.rank, r.before_rank) for r in results] == [(1, 3), (2, 2), (3, 1)]
    assert [r.score for r in results] == [0.2, 0.1, 0.0]


def test_equal_scores_are_ordered_by_chunk_id_and_all_are_kept():
    results = rerank("q", candidates(*["no"] * 7)[::-1], FakeReranker())
    assert [r.chunk_id for r in results] == [f"id{i}" for i in range(1, 8)]


def test_the_reranker_reads_the_heading_path_with_each_chunk():
    reranker = FakeReranker()
    rerank("  How? ", candidates("one", "two", path="Guide > Part"), reranker)
    assert reranker.sent == [("How?", ["Guide > Part\n\none", "Guide > Part\n\ntwo"])]


def test_no_candidates_means_no_call():
    reranker = FakeReranker()
    assert rerank("q", [], reranker) == [] and reranker.sent == []


def test_an_empty_question_is_rejected_before_calling():
    reranker = FakeReranker()
    with pytest.raises(RetrievalError):
        rerank("  ", candidates("yes"), reranker)
    assert reranker.sent == []


def test_a_wrong_number_of_scores_is_an_error():
    with pytest.raises(RetrievalError, match="1 scores for 2"):
        rerank("q", candidates("a", "b"), lambda question, texts: [0.5])


# --- the command and the report, with real indexes ---


class FakeEmbedder:
    model = MODEL
    tokens = 0
    cost = 0.0

    def __call__(self, texts):
        # A different similarity to every chunk, so the dense order has no ties.
        return [[30.0 - i for i in range(30)] for _ in texts]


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


def run(monkeypatch, command, *arguments):
    monkeypatch.setattr(sys, "argv", ["command", *arguments])
    return command.main()


def test_the_command_reranks_twenty_candidates_and_shows_five(data, monkeypatch, capsys):
    reranker = FakeReranker()
    monkeypatch.setattr(search_command, "OpenRouterReranker", lambda: reranker)
    code = run(monkeypatch, search_command, "pool answer", "--search", "keyword",
               "--rerank", "--data-dir", str(data))
    output = capsys.readouterr().out

    assert code == 0
    assert len(reranker.sent[0][1]) == 20
    assert output.count("before reranking: #") == 5
    assert "before reranking: #1, now #1" in output


def test_without_rerank_the_command_shows_ten_and_calls_nothing(data, monkeypatch, capsys):
    def no_api():
        raise AssertionError("no reranker without --rerank")

    monkeypatch.setattr(search_command, "OpenRouterReranker", no_api)
    code = run(monkeypatch, search_command, "pool", "--search", "keyword", "--data-dir", str(data))
    output = capsys.readouterr().out

    assert code == 0
    assert output.count("matched:") == 10 and "no API call" in output


def test_rerank_needs_a_single_list(monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, search_command, "pool", "--search", "both", "--rerank")


def test_the_report_scores_each_chunk_once_per_question(data, tmp_path, monkeypatch, capsys):
    questions = tmp_path / "questions.jsonl"
    rows = [
        {"id": "q1", "question": "pool answer",
         "expected": [{"source_file": "guide.md", "snippet": "The pool answer is yes yes."}]},
        {"id": "q2", "question": "pool colour", "expected": None},
    ]
    questions.write_text("".join(json.dumps(row) + "\n" for row in rows))
    reranker = FakeReranker()
    monkeypatch.setattr(evaluation_command, "OpenRouterReranker", lambda: reranker)
    monkeypatch.setattr(evaluation_command, "OpenRouterEmbedder", FakeEmbedder)

    code = run(monkeypatch, evaluation_command, "--rerank", "--strategy", "structure",
               "--data-dir", str(data), "--questions", str(questions))
    output = capsys.readouterr().out

    assert code == 0
    assert [question for question, _ in reranker.sent] == ["pool answer", "pool colour"]
    for _, documents in reranker.sent:  # one call for all three candidate lists
        assert len(documents) == len(set(documents)) >= 20
    assert ">1" in output  # the only "yes" chunk moves to the top
    assert "no answer" in output and "fake-reranker, 2 calls" in output

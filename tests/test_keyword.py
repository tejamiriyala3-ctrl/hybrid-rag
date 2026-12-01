"""Does keyword search rank the right chunks, offline, and only those that share a word?"""

import json
import sys

import pytest

from hybrid_rag.chunking import ChunkingConfig, build_chunks
from hybrid_rag.chunking.models import Chunk
from hybrid_rag.evaluation import __main__ as evaluation_command
from hybrid_rag.indexing import build_index, keyword_terms, load_indexes
from hybrid_rag.ingestion import ingest_path
from hybrid_rag.jsonl import write_jsonl
from hybrid_rag.retrieval import RetrievalError, keyword_search, matched_words
from hybrid_rag.retrieval import __main__ as search_command

TEXTS = [
    "Requests raise ConnectTimeout when the server is slow.",
    "Set max_keepalive_connections to limit the pool.",
    "Use SSL_CERT_FILE to load certificates.",
    "Install the package with pip.",
    "Proxies are set with HTTP_PROXY.",
]


def unrelated_vectors(texts):
    """One direction per text, so that no chunk looks like a duplicate."""
    return [[float(i == j) for j in range(len(texts))] for i in range(len(texts))]


def chunk(index, text, source="doc.md", chunk_id=None):
    return Chunk(
        chunk_id=chunk_id or f"abc:structure:{index}", doc_id="abc", source_file=source,
        strategy="structure", chunk_index=index, section_heading=None, heading_path=None,
        page_number=None, start_char=0, end_char=len(text), char_count=len(text), text=text,
    )


def index_of(data, chunks):
    write_jsonl(data / "chunks" / "structure.jsonl", chunks)
    build_index(data, "structure", unrelated_vectors, "fake-model")
    return load_indexes(data, "structure")


@pytest.fixture
def indexes(tmp_path):
    return index_of(tmp_path, [chunk(i, text) for i, text in enumerate(TEXTS)])


def found(results):
    return [r.chunk["chunk_index"] for r in results]


@pytest.mark.parametrize(
    ("question", "best"),
    [
        ("What does SSL_CERT_FILE do?", 2),
        ("keepalive", 1),
        ("Why do I get a ConnectTimeout?", 0),
        ("timeout", 0),  # a part of ConnectTimeout
    ],
)
def test_exact_names_and_their_parts_rank_first(indexes, question, best):
    assert found(keyword_search(indexes, question))[0] == best


def test_results_are_ranked_by_score_and_only_share_words(indexes):
    results = keyword_search(indexes, "set the max_keepalive_connections")

    assert found(results) == [1, 4]  # the others share no word, so fewer than k
    assert [r.rank for r in results] == [1, 2]
    assert results[0].score > results[1].score
    scores = indexes.bm25.get_scores(keyword_terms("set the max_keepalive_connections"))
    assert [r.score for r in results] == pytest.approx([scores[1], scores[4]])
    assert results[0].chunk["text"] == TEXTS[1]


@pytest.mark.parametrize("question", ["how is the", "how do I?", "xylophone", "!!!"])
def test_nothing_is_returned_without_a_meaningful_shared_word(indexes, question):
    assert keyword_search(indexes, question) == []


def test_a_word_in_exactly_half_the_chunks_is_still_found(tmp_path):
    texts = ["shared alpha", "shared beta", "gamma delta", "epsilon zeta"]
    results = keyword_search(index_of(tmp_path, [chunk(i, t) for i, t in enumerate(texts)]), "shared")

    assert found(results) == [0, 1]
    assert [r.score for r in results] == [0.0, 0.0]  # the library's score for "half"


def test_equal_scores_are_ordered_by_chunk_id(tmp_path):
    chunks = [
        chunk(0, "alpha one", source="a.md", chunk_id="z:structure:0"),
        chunk(0, "alpha two", source="b.md", chunk_id="a:structure:0"),
        chunk(0, "unrelated words", source="c.md", chunk_id="c:structure:0"),
        chunk(0, "other things", source="d.md", chunk_id="d:structure:0"),
        chunk(0, "more filler", source="e.md", chunk_id="e:structure:0"),
    ]
    results = keyword_search(index_of(tmp_path, chunks), "alpha")
    assert [r.chunk_id for r in results] == ["a:structure:0", "z:structure:0"]


def test_k_limits_the_results(indexes):
    assert len(keyword_search(indexes, "set", k=1)) == 1


@pytest.mark.parametrize(("question", "k"), [("", 10), ("  \n", 10), ("pool", 0)])
def test_bad_requests_are_rejected(indexes, question, k):
    with pytest.raises(RetrievalError):
        keyword_search(indexes, question, k)


def test_a_chunk_of_only_common_words_does_no_harm(tmp_path):
    indexes = index_of(tmp_path, [chunk(0, "to be or not"), chunk(1, "of the and")])
    assert found(keyword_search(indexes, "the not")) == [0]
    # Even a collection with no usable word at all must load.
    empty = index_of(tmp_path / "empty", [chunk(0, "of the and")])
    assert keyword_search(empty, "of the pool") == []


def test_matched_words_explain_a_result(indexes):
    question = "How is the pool limit set, the POOL limit?"
    assert matched_words(question, indexes.chunks[1]) == ["pool", "limit", "set"]


def no_api(*args, **kwargs):
    raise AssertionError("keyword search must not need the API")


def test_the_keyword_command_runs_without_the_api(indexes, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(search_command, "OpenRouterEmbedder", no_api)
    monkeypatch.setattr(
        sys, "argv", ["search", "SSL_CERT_FILE", "--search", "keyword", "--data-dir", str(tmp_path)]
    )
    assert search_command.main() == 0
    output = capsys.readouterr().out
    assert "matched: ssl_cert_file, ssl, cert, file" in output
    assert "no API call" in output


def test_the_keyword_report_runs_without_the_api(tmp_path, monkeypatch, capsys):
    page, data = tmp_path / "guide.md", tmp_path / "data"
    page.write_text("# Pool\n\nSet max_keepalive_connections to limit the pool.\n\n# Other\n\nText.")
    ingest_path(page, data)
    build_chunks(data, ChunkingConfig("structure"))
    build_index(data, "structure", unrelated_vectors, "fake-model")
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({
        "id": "q1", "question": "How do I limit keepalive?",
        "expected": [{"source_file": "guide.md", "snippet": "limit the pool."}],
    }) + "\n")

    monkeypatch.setattr(evaluation_command, "OpenRouterEmbedder", no_api)
    monkeypatch.setattr(sys, "argv", [
        "report", "--search", "keyword", "--strategy", "structure",
        "--data-dir", str(data), "--questions", str(questions),
    ])
    assert evaluation_command.main() == 0
    output = capsys.readouterr().out
    assert "structure  keyword" in output and "1/1" in output

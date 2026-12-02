"""Does dense retrieval return the right chunks, in the right order, with their labels?"""

import math
import random

import pytest

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.indexing import build_index, load_indexes
from hybrid_rag.jsonl import write_jsonl
from hybrid_rag.retrieval import RetrievalError, dense_search, search_vector
from hybrid_rag.retrieval.__main__ import build_parser

MODEL = "fake-model"
QUESTION = [1.0, 0.0, 0.0]


def index_of(data, vectors):
    """Index one chunk per vector and return the loaded indexes."""
    chunks = [
        Chunk(
            chunk_id=f"abc:structure:{i}", doc_id="abc", source_file="doc.md",
            strategy="structure", chunk_index=i, section_heading="Part",
            heading_path="Guide > Part", page_number=None, start_char=i * 10,
            end_char=i * 10 + 8, char_count=8, text=f"chunk {i:02}",
        )
        for i in range(len(vectors))
    ]
    write_jsonl(data / "chunks" / "structure.jsonl", chunks)
    build_index(data, "structure", lambda texts: vectors, MODEL)
    return load_indexes(data, "structure")


def asking(vector, seen=None):
    def embed(texts):
        if seen is not None:
            seen.extend(texts)
        return [vector]

    return embed


def must_not_run(texts):
    raise AssertionError("embedded a request that should have been rejected")


# Similarity to QUESTION: chunk 0 is 0.0, chunk 1 is 1.0, chunk 2 is 0.6
VECTORS = [[0.0, 1.0, 0.0], [5.0, 0.0, 0.0], [0.6, 0.0, 0.8]]


def test_results_come_most_similar_first_with_cosine_scores_and_labels(tmp_path):
    results = dense_search(index_of(tmp_path, VECTORS), "why?", asking(QUESTION), MODEL)

    assert [r.chunk_id for r in results] == [f"abc:structure:{i}" for i in (1, 2, 0)]
    assert [r.rank for r in results] == [1, 2, 3]
    assert [r.score for r in results] == pytest.approx([1.0, 0.6, 0.0], abs=1e-5)
    best = results[0].chunk
    assert (best["source_file"], best["heading_path"], best["text"]) == (
        "doc.md", "Guide > Part", "chunk 01",
    )


def test_equal_scores_are_ordered_by_chunk_id(tmp_path):
    side = math.sqrt(0.75)  # both are 0.5 similar to the question, but not to each other
    indexes = index_of(tmp_path, [[0.5, side, 0.0], [0.5, -side, 0.0]])
    results = search_vector(indexes, QUESTION)

    assert [r.chunk_id for r in results] == ["abc:structure:0", "abc:structure:1"]


@pytest.mark.parametrize(("k", "expected"), [(1, 1), (2, 2), (3, 3), (50, 3)])
def test_k_limits_the_results_and_may_exceed_the_collection(tmp_path, k, expected):
    results = dense_search(index_of(tmp_path, VECTORS), "why?", asking(QUESTION), MODEL, k)
    assert len(results) == expected


def test_the_question_is_embedded_as_typed(tmp_path):
    seen = []
    dense_search(index_of(tmp_path, VECTORS), "  How long? \n", asking(QUESTION, seen), MODEL)
    assert seen == ["How long?"]  # only outer space removed, nothing added


@pytest.mark.parametrize(("question", "k"), [("", 10), ("   \n", 10), ("why?", 0), ("why?", -1)])
def test_bad_requests_are_rejected_before_embedding(tmp_path, question, k):
    with pytest.raises(RetrievalError):
        dense_search(index_of(tmp_path, VECTORS), question, must_not_run, MODEL, k)


def test_a_different_model_is_rejected_before_embedding(tmp_path):
    with pytest.raises(RetrievalError, match="different models"):
        dense_search(index_of(tmp_path, VECTORS), "why?", must_not_run, "another-model")


def test_the_search_is_exact(tmp_path):
    """Checked against a plain calculation for each chunk, in the same order."""
    numbers = random.Random(7)
    vectors = [[numbers.gauss(0, 1) for _ in range(12)] for _ in range(60)]
    indexes = index_of(tmp_path, vectors)

    def cosine(a, b):
        return sum(x * y for x, y in zip(a, b)) / (
            math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
        )

    for _ in range(5):
        question = [numbers.gauss(0, 1) for _ in range(12)]
        expected = sorted(range(60), key=lambda i: -cosine(vectors[i], question))[:10]
        found = search_vector(indexes, question, 10)
        assert [r.chunk_id for r in found] == [f"abc:structure:{i}" for i in expected]
        assert [r.score for r in found] == pytest.approx([cosine(vectors[i], question) for i in expected], abs=1e-5)


def test_the_command_searches_structure_chunks_by_meaning_by_default():
    assert build_parser().parse_args(["why?"]).strategy == "structure"
    assert build_parser().parse_args(["why?"]).search == "dense"
    assert build_parser().parse_args(["why?", "--strategy", "all"]).strategy == "all"

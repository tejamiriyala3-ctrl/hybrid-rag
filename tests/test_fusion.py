"""Are the two ranked lists merged as Reciprocal Rank Fusion says they should be?"""

import sys

import pytest

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.indexing import build_index, load_indexes
from hybrid_rag.jsonl import write_jsonl
from hybrid_rag.retrieval import (
    CANDIDATES,
    Result,
    RetrievalError,
    fuse,
    hybrid_search,
    keyword_search,
    search_vector,
)
from hybrid_rag.retrieval import __main__ as search_command

MODEL = "fake-model"


def ranked(*names):
    """A result list in which the chunks come in the given order."""
    return [Result(rank, 1.0 / rank, {"chunk_id": name}) for rank, name in enumerate(names, 1)]


def ids(results):
    return [r.chunk_id for r in results]


def test_points_come_from_ranks_and_are_added_across_lists():
    results = fuse(ranked("a", "b", "c"), ranked("c", "d"))

    assert ids(results) == ["c", "a", "b", "d"]
    assert [r.score for r in results] == pytest.approx(
        [0.7 / 63 + 0.3 / 61, 0.7 / 61, 0.7 / 62, 0.3 / 62]
    )
    assert [(r.dense_rank, r.keyword_rank) for r in results] == [
        (3, 1), (1, None), (2, None), (None, 2),
    ]
    assert [r.rank for r in results] == [1, 2, 3, 4]


def test_agreement_can_beat_a_single_first_place():
    dense = ranked(*[f"d{i}" for i in range(1, 15)], "shared")  # shared is 15th
    results = fuse(dense, ranked("k1", "k2", "shared"))

    assert results[0].chunk_id == "shared"
    assert results[0].score == pytest.approx(0.7 / 75 + 0.3 / 63)
    assert results[1].chunk_id == "d1"


@pytest.mark.parametrize(("weight", "expected"), [(1.0, ["a", "b", "c"]), (0.0, ["c", "d", "a"])])
def test_a_weight_of_one_or_zero_reproduces_a_single_search(weight, expected):
    results = fuse(ranked("a", "b", "c"), ranked("c", "d", "a"), weight)
    assert ids(results) == expected


@pytest.mark.parametrize("empty", ["dense", "keyword"])
def test_an_empty_list_leaves_the_other_order_unchanged(empty):
    lists = {"dense": ranked("a", "b", "c"), "keyword": ranked("a", "b", "c")}
    lists[empty] = []
    assert ids(fuse(lists["dense"], lists["keyword"])) == ["a", "b", "c"]


def test_nothing_from_either_search_gives_nothing():
    assert fuse([], []) == []


def test_equal_scores_are_ordered_by_chunk_id():
    results = fuse(ranked("z", "a"), ranked("a", "z"), dense_weight=0.5)
    assert ids(results) == ["a", "z"]
    assert results[0].score == results[1].score


@pytest.mark.parametrize(("weight", "reaches_candidates"), [(0.7, False), (0.5, True)])
def test_whether_a_keyword_only_chunk_can_be_a_candidate(weight, reaches_candidates):
    dense = ranked(*[f"d{i:02}" for i in range(CANDIDATES)])
    results = fuse(dense, ranked("keyword-only"), weight)

    assert len(results) == CANDIDATES
    assert ("keyword-only" in ids(results)) is reaches_candidates


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan")])
def test_an_impossible_weight_is_rejected(weight):
    with pytest.raises(RetrievalError):
        fuse(ranked("a"), ranked("b"), weight)


# --- with real indexes ---


def unrelated_vectors(texts):
    return [[float(i == j) for j in range(len(texts))] for i in range(len(texts))]


def must_not_run(texts):
    raise AssertionError("embedded although it should not have")


@pytest.fixture
def indexes(tmp_path):
    texts = [f"filler number{i}" for i in range(28)] + ["Set SSL_CERT_FILE here.", "pool size"]
    chunks = [
        Chunk(
            chunk_id=f"abc:structure:{i:02}", doc_id="abc", source_file="doc.md",
            strategy="structure", chunk_index=i, section_heading=None, heading_path=None,
            page_number=None, start_char=0, end_char=len(text), char_count=len(text), text=text,
        )
        for i, text in enumerate(texts)
    ]
    write_jsonl(tmp_path / "chunks" / "structure.jsonl", chunks)
    build_index(tmp_path, "structure", unrelated_vectors, MODEL)
    return load_indexes(tmp_path, "structure")


def asking_for(chunk_number):
    """Embeds any question next to one chunk's vector."""
    return lambda texts: [[float(j == chunk_number) for j in range(30)]]


def test_hybrid_search_merges_twenty_from_each_search(indexes):
    results = hybrid_search(indexes, "SSL_CERT_FILE", asking_for(3), MODEL, dense_weight=0.5)
    dense = search_vector(indexes, asking_for(3)([])[0], CANDIDATES)
    keyword = keyword_search(indexes, "SSL_CERT_FILE", CANDIDATES)

    assert results == fuse(dense, keyword, 0.5)
    assert len(results) == CANDIDATES
    assert {r.chunk["chunk_index"] for r in results[:2]} == {3, 28}  # best of each search


def test_k_shortens_the_list_without_changing_its_order(indexes):
    twenty = hybrid_search(indexes, "pool", asking_for(3), MODEL)
    assert hybrid_search(indexes, "pool", asking_for(3), MODEL, k=5) == twenty[:5]
    assert len(hybrid_search(indexes, "pool", asking_for(3), MODEL, k=25)) == 25


def test_dense_weight_zero_is_keyword_search_and_costs_nothing(indexes):
    results = hybrid_search(indexes, "pool size", must_not_run, "any-model", dense_weight=0)
    assert ids(results) == ids(keyword_search(indexes, "pool size", CANDIDATES))


@pytest.mark.parametrize(
    ("question", "weight", "k", "model"),
    [("", 0.7, 10, MODEL), ("pool", 2, 10, MODEL), ("pool", 0.7, 0, MODEL),
     ("pool", 0.7, 10, "another-model")],
)
def test_bad_requests_are_rejected_before_embedding(indexes, question, weight, k, model):
    with pytest.raises(RetrievalError):
        hybrid_search(indexes, question, must_not_run, model, weight, k)


def run_command(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["search", *arguments])
    return search_command.main()


def test_the_hybrid_command_shows_both_ranks(indexes, tmp_path, monkeypatch, capsys):
    def no_api():
        raise AssertionError("dense weight 0 must not need the API")

    monkeypatch.setattr(search_command, "OpenRouterEmbedder", no_api)
    code = run_command(
        monkeypatch, "pool size", "--search", "hybrid", "--dense-weight", "0",
        "--data-dir", str(tmp_path),
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "dense rank: not run | keyword rank: 1" in output
    assert "no API call" in output


def test_a_weight_without_hybrid_search_is_refused(monkeypatch):
    with pytest.raises(SystemExit):
        run_command(monkeypatch, "pool", "--dense-weight", "0.5")

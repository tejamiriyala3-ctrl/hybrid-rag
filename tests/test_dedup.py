"""Are near-identical chunks left out of both indexes, recorded, and only those?"""

import math
from dataclasses import asdict

import pytest

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.indexing import (
    build_index,
    check_index,
    index_text,
    keyword_terms,
    load_indexes,
    load_report,
)
from hybrid_rag.jsonl import write_jsonl


def chunk(source, text, index=0, path=None):
    return Chunk(
        chunk_id=f"{source}:structure:{index}", doc_id=source, source_file=f"{source}.md",
        strategy="structure", chunk_index=index, section_heading=path, heading_path=path,
        page_number=None, start_char=0, end_char=len(text), char_count=len(text), text=text,
    )


def at_similarity(value, axis=1):
    """A vector whose cosine similarity to BASE is `value`."""
    vector = [value, 0.0, 0.0, 0.0]
    vector[axis] = math.sqrt(1 - value**2)
    return vector


BASE = [1.0, 0.0, 0.0, 0.0]
OTHER = [0.0, 0.0, 0.0, 1.0]  # unrelated to everything above

ORIGINAL = chunk("a", "Requests stop after five seconds.")
NEAR_COPY = chunk("b", "Requests stop after 5 seconds.")
SIMILAR = chunk("c", "Connections stop after five seconds.")
UNRELATED = chunk("d", "Install the package with pip.")


def build(data, pairs, threshold=0.95):
    """Index (chunk, vector) pairs and return the report."""
    write_jsonl(data / "chunks" / "structure.jsonl", [c for c, _ in pairs])
    vectors = {index_text(asdict(c)): vector for c, vector in pairs}
    return build_index(
        data, "structure", lambda texts: [vectors[t] for t in texts], "fake-model", threshold
    )


def indexed(data):
    return [c["source_file"] for c in load_indexes(data, "structure").chunks]


PAIRS = [
    (ORIGINAL, BASE),
    (NEAR_COPY, at_similarity(0.97, axis=1)),
    (SIMILAR, at_similarity(0.94, axis=2)),
    (UNRELATED, OTHER),
]


def test_a_near_copy_is_skipped_and_a_close_call_is_kept_and_listed(tmp_path):
    near, close = build(tmp_path, PAIRS)

    assert (near.skipped, near.reason, near.source_file) == (True, "similar meaning", "b.md")
    assert near.similarity == pytest.approx(0.97)
    assert (close.skipped, close.reason, close.source_file) == (False, "close call", "c.md")
    assert close.similarity == pytest.approx(0.94)
    assert near.match_id == close.match_id == ORIGINAL.chunk_id
    assert load_report(tmp_path, "structure") == [near, close]
    assert indexed(tmp_path) == ["a.md", "c.md", "d.md"]


def test_a_skipped_chunk_is_in_neither_index_and_the_check_accepts_that(tmp_path):
    build(tmp_path, PAIRS)
    indexes = load_indexes(tmp_path, "structure")

    assert indexes.collection.count() == indexes.bm25.corpus_size == 3
    assert indexes.collection.get(ids=[NEAR_COPY.chunk_id])["ids"] == []
    assert not any(indexes.bm25.get_scores(keyword_terms("5")))  # only the copy had "5"
    assert check_index(tmp_path, "structure") == []


def test_the_same_text_is_skipped_even_under_another_heading(tmp_path):
    first = chunk("a", "client = httpx.Client()\nclient.close()", path="Clients")
    second = chunk("b", "client = httpx.Client()   \n\n  client.close()", path="Cleanup")
    (finding,) = build(tmp_path, [(first, BASE), (second, OTHER)])

    assert (finding.skipped, finding.reason) == (True, "same text")
    assert finding.similarity == 0.0  # the vectors alone would have kept it
    assert indexed(tmp_path) == ["a.md"]


def test_the_first_file_wins_whatever_the_order_of_the_chunk_file(tmp_path):
    build(tmp_path, [(NEAR_COPY, at_similarity(0.97)), (ORIGINAL, BASE)])
    assert indexed(tmp_path) == ["a.md"]


def test_chunks_are_compared_only_with_kept_ones(tmp_path):
    # The third is very like the skipped second, but not like the kept first.
    angle = math.acos(0.96)
    third = [math.cos(2 * angle), math.sin(2 * angle), 0.0, 0.0]
    build(tmp_path, [(ORIGINAL, BASE), (NEAR_COPY, at_similarity(0.96)), (SIMILAR, third)])

    assert indexed(tmp_path) == ["a.md", "c.md"]


def test_running_again_gives_the_same_result(tmp_path):
    first = build(tmp_path, PAIRS)
    before = load_indexes(tmp_path, "structure").chunks

    assert build(tmp_path, PAIRS) == first  # nothing matches its own stored copy
    assert load_indexes(tmp_path, "structure").chunks == before


def test_a_skipped_copy_returns_when_the_original_is_removed(tmp_path):
    build(tmp_path, PAIRS)
    assert build(tmp_path, PAIRS[1:])[0].reason == "close call"
    assert "b.md" in indexed(tmp_path)


def test_an_already_indexed_chunk_is_removed_once_it_counts_as_a_duplicate(tmp_path):
    build(tmp_path, [(NEAR_COPY, at_similarity(0.97))])
    build(tmp_path, [(ORIGINAL, BASE), (NEAR_COPY, at_similarity(0.97))])

    assert indexed(tmp_path) == ["a.md"]
    assert check_index(tmp_path, "structure") == []


@pytest.mark.parametrize(
    ("threshold", "kept"),
    [(0.98, ["a.md", "b.md", "c.md", "d.md"]), (0.93, ["a.md", "d.md"])],
)
def test_the_threshold_can_be_changed(tmp_path, threshold, kept):
    build(tmp_path, PAIRS, threshold)
    assert indexed(tmp_path) == kept


@pytest.mark.parametrize("threshold", [0, -0.5, 1.2])
def test_an_impossible_threshold_is_rejected_before_embedding(tmp_path, threshold):
    def must_not_run(texts):
        raise AssertionError("embedded despite a bad threshold")

    with pytest.raises(ValueError):
        build_index(tmp_path, "structure", must_not_run, "fake-model", threshold)


def test_check_notices_a_skipped_chunk_that_changed(tmp_path):
    build(tmp_path, PAIRS)
    edited = chunk("b", "Something entirely different now.")
    chunks = [ORIGINAL, edited, SIMILAR, UNRELATED]
    write_jsonl(tmp_path / "chunks" / "structure.jsonl", chunks)

    assert check_index(tmp_path, "structure") == [
        "1 chunks listed as skipped but changed or gone"
    ]


def test_check_notices_a_lost_report(tmp_path):
    build(tmp_path, PAIRS)
    (tmp_path / "index" / "duplicates_structure.jsonl").unlink()

    assert check_index(tmp_path, "structure") == ["1 chunks missing from the index"]

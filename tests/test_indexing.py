"""Do the vector index and the keyword index hold the same chunks, and stay that way?"""

import hashlib

import pytest

from hybrid_rag.chunking.models import Chunk
from hybrid_rag.embeddings import EmbeddingError
from hybrid_rag.indexing import (
    IndexingError,
    build_index,
    check_index,
    keyword_terms,
    load_indexes,
    tokenize,
)
from hybrid_rag.jsonl import write_jsonl

MODEL = "fake-model"


def chunk(index, text, path=None, strategy="structure", page=None):
    return Chunk(
        chunk_id=f"abc:{strategy}:{index}", doc_id="abc", source_file="doc.md",
        strategy=strategy, chunk_index=index,
        section_heading=path.split(" > ")[-1] if path else None, heading_path=path,
        page_number=page, start_char=index * 100, end_char=index * 100 + len(text),
        char_count=len(text), text=text,
    )


CHUNKS = [
    chunk(0, "Requests give up after five seconds.", "Guide > Timeouts"),
    chunk(1, "Set max_keepalive_connections to limit the pool.", "Guide > Limits"),
    chunk(2, "A page without any heading.", page=7),
]


def save(data, chunks, strategy="structure"):
    write_jsonl(data / "chunks" / f"{strategy}.jsonl", chunks)


class FakeEmbedder:
    """Stands in for a real model and remembers what it was asked to embed.

    Different texts get unrelated vectors, so none looks like a duplicate.
    """

    def __init__(self, dimensions=16):
        self.dimensions = dimensions
        self.seen = []

    def __call__(self, texts):
        self.seen.extend(texts)
        return [
            [byte - 127.5 for byte in hashlib.sha256(text.encode()).digest()[: self.dimensions]]
            for text in texts
        ]


def build(data, chunks, embed=None, strategy="structure", model=MODEL):
    save(data, chunks, strategy)
    build_index(data, strategy, embed or FakeEmbedder(), model)
    return load_indexes(data, strategy)


def test_both_indexes_hold_the_same_chunks_with_their_labels(tmp_path):
    indexes = build(tmp_path, CHUNKS)

    assert indexes.collection.count() == indexes.bm25.corpus_size == 3
    assert [c["chunk_id"] for c in indexes.chunks] == [c.chunk_id for c in CHUNKS]
    first, _, page = indexes.chunks
    assert first["source_file"] == "doc.md"
    assert (first["chunk_index"], first["section_heading"]) == (0, "Timeouts")
    assert (first["strategy"], first["char_count"]) == ("structure", len(CHUNKS[0].text))
    assert (page["section_heading"], page["page_number"]) == (None, 7)
    assert check_index(tmp_path, "structure") == []


def test_heading_path_is_indexed_but_the_stored_text_is_unchanged(tmp_path):
    embed = FakeEmbedder()
    indexes = build(tmp_path, CHUNKS, embed)

    assert embed.seen[0] == "Guide > Timeouts\n\nRequests give up after five seconds."
    assert embed.seen[2] == "A page without any heading."  # no heading, nothing added
    assert indexes.chunks[0]["text"] == "Requests give up after five seconds."
    assert indexes.bm25.get_scores(keyword_terms("timeouts"))[0] > 0  # only in the heading


def test_keyword_search_finds_an_exact_name_and_its_parts(tmp_path):
    indexes = build(tmp_path, CHUNKS)
    for query in ("max_keepalive_connections", "keepalive"):
        scores = list(indexes.bm25.get_scores(keyword_terms(query)))
        assert scores.index(max(scores)) == 1 and max(scores) > 0


def test_vectors_are_compared_by_cosine_similarity(tmp_path):
    indexes = build(tmp_path, CHUNKS, lambda texts: [[3.0, 0.0], [0.0, 5.0], [7.0, 7.0]])
    found = indexes.collection.query(query_embeddings=[[1.0, 0.0]], n_results=3)

    assert found["ids"][0] == ["abc:structure:0", "abc:structure:2", "abc:structure:1"]
    assert found["distances"][0] == pytest.approx([0.0, 1 - 0.5**0.5, 1.0], abs=1e-5)


def test_rebuilding_updates_removes_and_never_duplicates(tmp_path):
    build(tmp_path, CHUNKS)
    assert build(tmp_path, CHUNKS).collection.count() == 3

    # Same ID with new text and no heading any more; the other two chunks are gone.
    indexes = build(tmp_path, [chunk(0, "Completely new words.")])

    (only,) = indexes.chunks
    assert (only["text"], only["section_heading"], only["heading_path"]) == (
        "Completely new words.", None, None,
    )
    assert indexes.collection.count() == indexes.bm25.corpus_size == 1
    assert check_index(tmp_path, "structure") == []


def test_a_failed_embedding_run_leaves_the_old_index_untouched(tmp_path):
    before = build(tmp_path, CHUNKS).chunks

    def failing(texts):
        raise EmbeddingError("no credits")

    with pytest.raises(EmbeddingError):
        build(tmp_path, [chunk(0, "New words.")], failing)
    assert load_indexes(tmp_path, "structure").chunks == before


def test_check_reports_an_index_that_is_behind_the_chunk_file(tmp_path):
    build(tmp_path, CHUNKS)
    save(tmp_path, [chunk(0, "Edited."), CHUNKS[1], chunk(3, "Added.")])

    assert check_index(tmp_path, "structure") == [
        "1 chunks missing from the index",
        "1 chunks in the index but not in the chunk file",
        "1 chunks with different text or labels",
    ]


def test_each_strategy_has_its_own_indexes(tmp_path):
    build(tmp_path, CHUNKS)
    fixed = build(tmp_path, [chunk(0, "Only here.", strategy="fixed")], strategy="fixed")

    assert fixed.collection.count() == 1
    assert load_indexes(tmp_path, "structure").collection.count() == 3


def test_changing_the_embedding_model_starts_a_fresh_collection(tmp_path):
    build(tmp_path, CHUNKS)
    indexes = build(tmp_path, CHUNKS, FakeEmbedder(dimensions=24), model="another-model")

    assert indexes.collection.metadata["model"] == "another-model"
    assert indexes.collection.count() == 3


def test_missing_chunks_or_index_give_a_helpful_error(tmp_path):
    with pytest.raises(IndexingError, match="hybrid_rag.chunking"):
        build_index(tmp_path, "structure", FakeEmbedder(), MODEL)
    with pytest.raises(IndexingError, match="hybrid_rag.indexing"):
        load_indexes(tmp_path, "structure")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello, World!", ["hello", "world"]),
        (
            "max_keepalive_connections",
            ["max_keepalive_connections", "max", "keepalive", "connections"],
        ),
        ("SSL_CERT_FILE", ["ssl_cert_file", "ssl", "cert", "file"]),
        ("httpx.ConnectTimeout.", ["httpx.connecttimeout", "httpx", "connecttimeout",
                                   "connect", "timeout"]),
        ("HTTPStatusError", ["httpstatuserror", "http", "status", "error"]),
        ("client.build_request()", ["client.build_request", "client", "build_request",
                                    "build", "request"]),
        ("Content-Type", ["content-type", "content", "type"]),
        ("__init__", ["__init__", "init"]),
    ],
)
def test_technical_names_are_kept_whole_and_in_parts(text, expected):
    assert tokenize(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How do I get a response?", ["get", "response"]),
        ("NO_PROXY is not set", ["no_proxy", "no", "proxy", "not", "set"]),
        ("raise_for_status", ["raise_for_status", "raise", "status"]),
        ("how do I?", []),
    ],
)
def test_keyword_search_ignores_common_words_but_not_meaningful_ones(text, expected):
    assert keyword_terms(text) == expected

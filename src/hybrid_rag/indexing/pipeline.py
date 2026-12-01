"""The two indexes of each chunking strategy, kept in step with each other.

The vector database (data/index/) stores each chunk's embedding, text and
labels. The BM25 keyword index is built in memory from those same stored chunks
each time it is loaded, so the two cannot drift apart. Near-identical chunks are
left out and listed in data/index/duplicates_<strategy>.jsonl.
"""

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from rank_bm25 import BM25Okapi

from ..embeddings import Embedder
from ..jsonl import read_jsonl, write_jsonl
from .dedup import THRESHOLD, Finding, check_threshold, find_duplicates, fingerprint
from .text import index_text, keyword_terms

# Saved next to each embedding. The chunk ID and text are stored as well.
LABELS = (
    "doc_id", "source_file", "strategy", "chunk_index", "section_heading",
    "heading_path", "page_number", "start_char", "end_char", "char_count",
)


class IndexingError(RuntimeError):
    """The index could not be built or read. The message says what to do."""


@dataclass(frozen=True)
class Indexes:
    """Both indexes of one strategy."""

    collection: Collection  # vector search
    chunks: list[dict]  # every stored chunk, in the order BM25 numbers them
    bm25: BM25Okapi  # keyword search


def _client(data_dir: Path) -> ClientAPI:
    return chromadb.PersistentClient(
        path=str(data_dir / "index"), settings=Settings(anonymized_telemetry=False)
    )


def _name(strategy: str) -> str:
    return f"chunks_{strategy}"


def _find(client: ClientAPI, strategy: str) -> Collection | None:
    try:
        # We always supply our own vectors, so Chroma needs no embedding model.
        return client.get_collection(_name(strategy), embedding_function=None)
    except NotFoundError:
        return None


def read_chunks(data_dir: Path, strategy: str) -> list[dict]:
    path = data_dir / "chunks" / f"{strategy}.jsonl"
    chunks = read_jsonl(path) if path.exists() else []
    if not chunks:
        raise IndexingError(
            f"no chunks in {path}. Run: python -m hybrid_rag.chunking --strategy {strategy}"
        )
    return chunks


def _report_path(data_dir: Path, strategy: str) -> Path:
    return data_dir / "index" / f"duplicates_{strategy}.jsonl"


def load_report(data_dir: Path, strategy: str) -> list[Finding]:
    """The skipped chunks and close calls of the last build."""
    path = _report_path(data_dir, strategy)
    return [Finding(**row) for row in read_jsonl(path)] if path.exists() else []


def build_index(
    data_dir: Path, strategy: str, embed: Embedder, model: str, threshold: float = THRESHOLD
) -> list[Finding]:
    """Rebuild one strategy's index from its chunk file, leaving duplicates out."""
    check_threshold(threshold)  # before spending anything
    chunks = read_chunks(data_dir, strategy)
    # Embed everything first. If this fails, the stored index has not been touched.
    vectors = embed([index_text(chunk) for chunk in chunks])
    if len(vectors) != len(chunks):
        raise IndexingError(f"expected {len(chunks)} embeddings, got {len(vectors)}")
    kept, findings = find_duplicates(chunks, vectors, threshold)
    chunks = [chunks[i] for i in kept]
    vectors = [vectors[i] for i in kept]

    client = _client(data_dir)
    collection = _find(client, strategy)
    if collection and (collection.metadata or {}).get("model") != model:
        client.delete_collection(_name(strategy))  # models cannot share a collection
        collection = None
    if collection is None:
        collection = client.create_collection(
            _name(strategy),
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"model": model},  # searches must embed questions with this model
            embedding_function=None,
        )

    ids = [chunk["chunk_id"] for chunk in chunks]
    stale = sorted(set(collection.get(include=[])["ids"]) - set(ids))
    batch = client.get_max_batch_size()
    for first in range(0, len(chunks), batch):
        part = chunks[first : first + batch]
        collection.upsert(
            ids=ids[first : first + batch],
            embeddings=vectors[first : first + batch],
            documents=[chunk["text"] for chunk in part],
            # An update keeps old labels unless told otherwise; None removes one.
            metadatas=[{label: chunk[label] for label in LABELS} for chunk in part],
        )
    for first in range(0, len(stale), batch):
        collection.delete(ids=stale[first : first + batch])
    # Written last. If anything above failed, check_index reports the difference.
    write_jsonl(_report_path(data_dir, strategy), findings)
    return findings


def load_indexes(data_dir: Path, strategy: str) -> Indexes:
    collection = _find(_client(data_dir), strategy)
    if collection is None or collection.count() == 0:
        raise IndexingError(
            f"'{strategy}' is not indexed. Run: python -m hybrid_rag.indexing --strategy {strategy}"
        )
    stored = collection.get(include=["documents", "metadatas"])
    chunks = [
        {"chunk_id": chunk_id, "text": text} | {label: labels.get(label) for label in LABELS}
        for chunk_id, text, labels in zip(
            stored["ids"], stored["documents"], stored["metadatas"], strict=True
        )
    ]
    chunks.sort(key=lambda c: (c["source_file"], c["chunk_index"]))
    # [""] stands in for a chunk with no words left; the library fails if all are empty.
    bm25 = BM25Okapi([keyword_terms(index_text(chunk)) or [""] for chunk in chunks])
    return Indexes(collection, chunks, bm25)


def check_index(data_dir: Path, strategy: str) -> list[str]:
    """Differences between the chunk file and the stored index. Empty means in sync.

    Every chunk in the file must be either indexed or listed as a skipped duplicate.
    """
    chunks = {chunk["chunk_id"]: chunk for chunk in read_chunks(data_dir, strategy)}
    skipped = {f.chunk_id: f for f in load_report(data_dir, strategy) if f.skipped}
    stored = {chunk["chunk_id"]: chunk for chunk in load_indexes(data_dir, strategy).chunks}
    expected = {
        chunk_id: {key: chunk[key] for key in ("chunk_id", "text", *LABELS)}
        for chunk_id, chunk in chunks.items()
    }
    counts = {
        "missing from the index": len(chunks.keys() - stored.keys() - skipped.keys()),
        "in the index but not in the chunk file": len(stored.keys() - chunks.keys()),
        "with different text or labels": sum(
            expected[i] != stored[i] for i in expected.keys() & stored.keys()
        ),
        "both indexed and listed as skipped": len(stored.keys() & skipped.keys()),
        "listed as skipped but changed or gone": sum(
            i not in chunks or fingerprint(chunks[i]) != finding.fingerprint
            for i, finding in skipped.items()
        ),
        "skipped as copies of a chunk that is not indexed": sum(
            finding.match_id not in stored for finding in skipped.values()
        ),
    }
    return [f"{count} chunks {problem}" for problem, count in counts.items() if count]

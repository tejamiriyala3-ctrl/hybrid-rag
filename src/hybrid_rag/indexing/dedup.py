"""Leave near-identical chunks out of an index, and record which ones and why."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .text import index_text

THRESHOLD = 0.95  # more similar than this means duplicate
CLOSE_CALL = 0.90  # from here up to the threshold: kept, but listed for review

SAME_TEXT = "same text"
SIMILAR = "similar meaning"
CLOSE = "close call"


@dataclass(frozen=True)
class Finding:
    """One line of the report: a chunk, and the indexed chunk it resembles."""

    skipped: bool
    reason: str  # SAME_TEXT, SIMILAR or CLOSE
    similarity: float  # cosine similarity of the two embeddings
    chunk_id: str
    source_file: str
    chunk_index: int
    match_id: str  # always a chunk that was kept
    match_file: str
    match_index: int
    fingerprint: str  # of this chunk's indexed text, so that later edits are noticed


def fingerprint(chunk: dict) -> str:
    return hashlib.sha256(index_text(chunk).encode("utf-8")).hexdigest()[:16]


def check_threshold(threshold: float) -> None:
    if not 0 < threshold <= 1:
        raise ValueError("the duplicate threshold must be above 0 and at most 1")


def _unit(vector: Sequence[float]) -> np.ndarray:
    """The vector scaled to length 1, so that a dot product is the cosine similarity."""
    array = np.asarray(vector, dtype=float)
    length = np.linalg.norm(array)
    return array / length if length else array


def find_duplicates(
    chunks: list[dict], vectors: Sequence[Sequence[float]], threshold: float = THRESHOLD
) -> tuple[list[int], list[Finding]]:
    """Return the positions of the chunks to keep, and what was found.

    Chunks are visited by file name and position, so the first copy wins. Each is
    compared only with chunks already kept, never with skipped ones or with an
    older stored index. A chunk is skipped if its text equals a kept chunk's text
    apart from spacing (whatever their headings), or if their similarity is above
    the threshold.
    """
    check_threshold(threshold)
    units = np.array([_unit(vector) for vector in vectors])
    kept: list[int] = []
    kept_texts: dict[str, int] = {}
    findings: list[Finding] = []

    def similarity(first: int, second: int) -> float:
        # Rounding removes floating point noise, such as 1.0000000002.
        return round(float(units[first] @ units[second]), 6)

    def record(reason: str, position: int, match: int) -> None:
        chunk, other = chunks[position], chunks[match]
        findings.append(
            Finding(
                skipped=reason != CLOSE,
                reason=reason,
                similarity=similarity(position, match),
                chunk_id=chunk["chunk_id"],
                source_file=chunk["source_file"],
                chunk_index=chunk["chunk_index"],
                match_id=other["chunk_id"],
                match_file=other["source_file"],
                match_index=other["chunk_index"],
                fingerprint=fingerprint(chunk),
            )
        )

    order = sorted(
        range(len(chunks)),
        key=lambda i: (chunks[i]["source_file"], chunks[i]["chunk_index"]),
    )
    for position in order:
        text = " ".join(chunks[position]["text"].split())
        if text in kept_texts:
            record(SAME_TEXT, position, kept_texts[text])
            continue
        if kept:
            nearest = kept[int(np.argmax(units[kept] @ units[position]))]
            closest = similarity(position, nearest)
            if closest > threshold:
                record(SIMILAR, position, nearest)
                continue
            if closest >= CLOSE_CALL:
                record(CLOSE, position, nearest)
        kept.append(position)
        kept_texts[text] = position
    return kept, findings

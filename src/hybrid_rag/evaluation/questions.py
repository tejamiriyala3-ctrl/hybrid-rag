"""Test questions, where their answers are, and how well a search finds them.

An answer is marked by a file and a short snippet of its text, never by a chunk
ID, so the same questions work for every chunking strategy.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from ..chunking.models import Document
from ..indexing import Indexes, IndexingError
from ..jsonl import read_jsonl
from ..retrieval import Result

CUTOFFS = (1, 5, 10, 20)
MRR_DEPTH = 10  # ranks below this count as a miss in the MRR


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    # (file, snippet) pairs, any one of which answers it. None: the documents have no answer.
    expected: tuple[tuple[str, str], ...] | None


@dataclass(frozen=True)
class AnswerSpan:
    """Where one accepted answer sits in its document."""

    source_file: str
    start: int
    end: int


def load_questions(path: Path) -> list[Question]:
    return [
        Question(
            row["id"],
            row["question"],
            None if row["expected"] is None
            else tuple((a["source_file"], a["snippet"]) for a in row["expected"]),
        )
        for row in read_jsonl(path)
    ]


def locate(documents: dict[str, Document], question: Question) -> list[AnswerSpan]:
    """The position of every accepted answer. Each snippet must occur exactly once."""
    spans = []
    for source_file, snippet in question.expected or ():
        if source_file not in documents:
            raise ValueError(f"{question.id}: the document '{source_file}' is not loaded")
        # Any run of spaces or line breaks matches any other, as PDF text wraps lines.
        pattern = r"\s+".join(re.escape(word) for word in snippet.split())
        found = list(re.finditer(pattern, documents[source_file].text))
        if len(found) != 1:
            raise ValueError(
                f"{question.id}: expected '{snippet}' exactly once in {source_file}, "
                f"found it {len(found)} times"
            )
        spans.append(AnswerSpan(source_file, found[0].start(), found[0].end()))
    return spans


def check_positions(indexes: Indexes, documents: dict[str, Document], strategy: str) -> None:
    """Hits are judged by position, so the index must match the loaded documents."""
    for chunk in indexes.chunks:
        document = documents.get(chunk["source_file"])
        if not document or document.text[chunk["start_char"] : chunk["end_char"]] != chunk["text"]:
            raise IndexingError(
                f"the '{strategy}' index is out of date. Run chunking and indexing again."
            )


def is_hit(chunk: dict, span: AnswerSpan) -> bool:
    """Does the chunk hold at least half of the answer snippet?

    Judged by position, so a cut through the snippet does not automatically count
    as a miss.
    """
    shared = min(chunk["end_char"], span.end) - max(chunk["start_char"], span.start)
    return chunk["source_file"] == span.source_file and 2 * shared >= span.end - span.start


def first_hit_rank(results: list[Result], spans: list[AnswerSpan]) -> int | None:
    return next(
        (r.rank for r in results if any(is_hit(r.chunk, span) for span in spans)), None
    )


def summarise(ranks: list[int | None]) -> dict[str, float]:
    """How many questions were answered within the top 1, 5, 10 and 20, and the MRR.

    MRR (mean reciprocal rank) averages 1 / rank of the first hit in the top 10,
    counting a miss as 0. It is 1.0 only if every answer comes first.
    """
    summary = {f"top {k}": sum(r is not None and r <= k for r in ranks) for k in CUTOFFS}
    found = sum(1 / r for r in ranks if r and r <= MRR_DEPTH)
    summary["MRR"] = found / len(ranks) if ranks else 0.0
    return summary

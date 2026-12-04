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


CATEGORIES = ("lookup", "multi-hop", "no-answer", "ambiguous")
SPLITS = ("dev", "test")

Evidence = tuple[tuple[str, str], ...]  # (file, snippet) alternatives: any one of them is enough


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    # Every (file, snippet) pair in the evidence, flattened: finding any one of them counts as a
    # hit for the plain ranking reports. None: the documents have no answer.
    expected: Evidence | None
    category: str = "lookup"  # one of CATEGORIES
    golden_answer: str | None = None  # what a good answer says, written from the documents
    key_points: tuple[str, ...] = ()  # the separate facts a correct answer must contain
    split: str = "dev"  # "test" questions are held out: never tune on them
    # Groups that are ALL required (a multi-hop question has one per document or section; an
    # ambiguous one has one per reading). Inside a group, any one alternative is enough.
    evidence: tuple[Evidence, ...] = ()
    tags: tuple[str, ...] = ()  # for example "misspelt-source"


def held_out_notice(split: str) -> str | None:
    """The reminder printed whenever the test split is part of a run."""
    if split in ("test", "all"):
        return ("HELD-OUT test questions are included. Do not tune anything (prompts, weights, "
                "threshold, chunking) on these results: run them once, at the end.")
    return None


def select(questions: list[Question], split: str) -> list[Question]:
    """The questions of one split, or all of them."""
    if split == "all":
        return list(questions)
    return [q for q in questions if q.split == split]


@dataclass(frozen=True)
class AnswerSpan:
    """Where one accepted answer sits in its document."""

    source_file: str
    start: int
    end: int


def _group(items: list[dict]) -> Evidence:
    return tuple((a["source_file"], a["snippet"]) for a in items)


def load_questions(path: Path) -> list[Question]:
    """Read a question file. The first form has `expected` only; the golden form adds the rest.

    A row has either `expected` (one group of alternatives, or null for no answer) or
    `evidence` (a list of groups that are all required).
    """
    questions = []
    for row in read_jsonl(path):
        if row.get("evidence"):
            groups = tuple(_group(group) for group in row["evidence"])
        elif row.get("expected"):
            groups = (_group(row["expected"]),)
        else:
            groups = ()
        category = row.get("category") or ("lookup" if groups else "no-answer")
        split = row.get("split", "dev")
        if category not in CATEGORIES:
            raise ValueError(f"{row['id']}: category must be one of {', '.join(CATEGORIES)}, not '{category}'")
        if split not in SPLITS:
            raise ValueError(f"{row['id']}: split must be one of {', '.join(SPLITS)}, not '{split}'")
        questions.append(
            Question(
                row["id"], row["question"],
                tuple(item for group in groups for item in group) or None,
                category, row.get("golden_answer"), tuple(row.get("key_points", ())), split,
                groups, tuple(row.get("tags", ())),
            )
        )
    return questions


def _find(documents: dict[str, Document], question: Question, source_file: str, snippet: str) -> AnswerSpan:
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
    return AnswerSpan(source_file, found[0].start(), found[0].end())


def locate(documents: dict[str, Document], question: Question) -> list[AnswerSpan]:
    """The position of every accepted answer. Each snippet must occur exactly once."""
    return [_find(documents, question, f, s) for f, s in question.expected or ()]


def locate_groups(documents: dict[str, Document], question: Question) -> list[list[AnswerSpan]]:
    """The positions of each required group: a list of alternatives for every group."""
    return [[_find(documents, question, f, s) for f, s in group] for group in question.evidence]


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

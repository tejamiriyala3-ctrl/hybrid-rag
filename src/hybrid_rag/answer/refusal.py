"""Step 12: saying "I don't know" properly.

When the documents clearly do not hold the answer, the system does not write one.
It returns what it found, what it could not find, and where to look instead.

Everything here is plain code with no language model, so the reader still gets it
when the free models are rate limited.
"""

import os
import re
from dataclasses import dataclass, field

from ..indexing import keyword_terms, tokenize
from ..retrieval import RerankedResult, RetrievalError

# The best chunk's relevance score (0 to 1) below which no answer is written. It belongs
# to this reranker's score scale and this document set. On the 17 starter questions the
# best scores fell in three groups: six unanswerable questions at 0.283 or less, one
# near-miss unanswerable question at 0.471, and ten answerable ones at 0.485 or more.
# 0.38 sits in the wide gap below the near-miss (a threshold in the thin gap between
# 0.471 and 0.485 would wrongly refuse answerable questions that score a little lower).
# The near-miss is left to the model, which declined it. MIN_RETRIEVAL_CONFIDENCE in
# .env overrides it.
DEFAULT_MIN_CONFIDENCE = 0.38
SETTING = "MIN_RETRIEVAL_CONFIDENCE"

TOP_PASSAGES = 3  # closest passages shown
TOP_DOCUMENTS = 3  # documents suggested
EXCERPT = 220  # characters of each passage shown

REASONS = ("low_retrieval", "model_declined", "unavailable")


def check_min_confidence(value: float) -> float:
    if not 0 <= value <= 1:
        raise RetrievalError(f"the minimum retrieval confidence must be from 0 to 1, not {value}")
    return value


def min_confidence() -> float:
    """The minimum from the settings (.env or the environment), or the default."""
    setting = os.environ.get(SETTING, "").strip()
    if not setting:
        return DEFAULT_MIN_CONFIDENCE
    try:
        return check_min_confidence(float(setting))
    except ValueError:
        raise RetrievalError(f"{SETTING} must be a number from 0 to 1, not '{setting}'") from None


@dataclass(frozen=True)
class Passage:
    source_file: str
    heading_path: str | None
    page_number: int | None
    score: float  # the reranker's relevance score
    excerpt: str


@dataclass(frozen=True)
class DocumentHint:
    source_file: str
    score: float  # the best relevance score of any of its passages
    headings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Refusal:
    reason: str  # one of REASONS
    detail: str  # a plain sentence saying why
    score: float | None  # the best relevance score, None if nothing was retrieved
    threshold: float | None
    passages: list[Passage]  # what was found: the closest passages, not answers
    missing_terms: list[str]  # terms of the question that none of those passages contain
    documents: list[DocumentHint]  # where to look by hand


def _excerpt(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= EXCERPT else text[: EXCERPT - 3].rstrip() + "..."


def build_refusal(
    reason: str, question: str, sources: list[RerankedResult], detail: str, threshold: float | None = None
) -> Refusal:
    passages = [
        Passage(
            s.chunk["source_file"], s.chunk.get("heading_path"), s.chunk.get("page_number"),
            s.score, _excerpt(s.chunk["text"]),
        )
        for s in sources[:TOP_PASSAGES]
    ]
    # Words are matched exactly (a plural does not match its singular), so this is a hint.
    present = {
        word for s in sources[:TOP_PASSAGES]
        for word in tokenize(f"{s.chunk.get('heading_path') or ''} {s.chunk['text']}")
    }
    missing = list(dict.fromkeys(term for term in keyword_terms(question) if term not in present))

    documents: dict[str, DocumentHint] = {}
    for s in sources:  # best first, so the first passage of a document sets its score
        name = s.chunk["source_file"]
        hint = documents.setdefault(name, DocumentHint(name, s.score))
        heading = s.chunk.get("heading_path")
        if heading and heading not in hint.headings and len(hint.headings) < 2:
            hint.headings.append(heading)
    return Refusal(
        reason, detail, sources[0].score if sources else None, threshold, passages, missing,
        list(documents.values())[:TOP_DOCUMENTS],
    )


_TITLES = {
    "low_retrieval": "No answer was written: the documents do not seem to cover this.",
    "model_declined": "No answer: the model read the closest passages and said they do not contain the answer.",
    "unavailable": "No answer could be written: the answer service could not be used.",
}


def format_refusal(refusal: Refusal) -> str:
    lines = [_TITLES[refusal.reason], f"  Why: {refusal.detail}", "", "What was found (the closest passages, not answers):"]
    if not refusal.passages:
        lines.append("  nothing")
    for number, passage in enumerate(refusal.passages, 1):
        where = passage.source_file
        if passage.heading_path:
            where += f" > {passage.heading_path}"
        if passage.page_number is not None:
            where += f", page {passage.page_number}"
        lines.append(f"  {number}. {where} (relevance {passage.score:.2f})")
        lines.append(f"     {passage.excerpt}")
    lines.append("")
    if refusal.missing_terms:
        lines.append(
            "What could not be found: these words from your question appear in none of those "
            "passages: " + ", ".join(refusal.missing_terms)
        )
    else:
        lines.append("What could not be found: every word of your question appears somewhere in those passages.")
    if refusal.documents:
        lines.append("")
        lines.append("Documents worth checking by hand:")
        for hint in refusal.documents:
            extra = f": {'; '.join(hint.headings)}" if hint.headings else ""
            lines.append(f"  - {hint.source_file} (best relevance {hint.score:.2f}){extra}")
    return "\n".join(lines)

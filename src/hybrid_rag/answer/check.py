"""Trying the answer pipeline on the starter questions.

It reports facts that can be measured without a judge: did the reply decline, was
the answer among the five chunks shown, does a chunk the reply cites hold it, and
are there citation numbers that match no chunk. With verification (Step 10) it adds
what the judge said about each claim. It does not judge whether the answer is
correct, only whether its sources support its claims.
"""

from dataclasses import dataclass

from ..evaluation import AnswerSpan, Question, is_hit
from .confidence import Confidence
from .pipeline import Answer
from .verify import Verification


@dataclass(frozen=True)
class CheckRow:
    id: str
    question: str
    answerable: bool
    declined: bool
    in_context: bool | None  # the answer is in one of the five chunks (None if unanswerable)
    cited_holds: bool | None  # a cited chunk holds the answer (None if unanswerable)
    invalid: list[int]
    uncited: bool
    model: str  # empty when no model was asked
    verification: Verification | None = None  # only when the judge was asked
    confidence: Confidence | None = None  # only when it was asked for
    retrieval: float | None = None  # the best chunk's relevance score, always known after reranking
    refusal: str | None = None  # why no answer was written: low_retrieval, model_declined or unavailable


def check_answer(
    question: Question,
    spans: list[AnswerSpan],
    answer: Answer,
    verification: Verification | None = None,
    confidence: Confidence | None = None,
) -> CheckRow:
    answerable = bool(question.expected)
    in_context = cited_holds = None
    if answerable:
        in_context = any(is_hit(s.chunk, span) for s in answer.sources for span in spans)
        cited_holds = any(
            is_hit(answer.sources[number - 1].chunk, span) for number in answer.cited for span in spans
        )
    return CheckRow(
        question.id, question.question, answerable, answer.declined, in_context, cited_holds,
        answer.invalid, answer.uncited, answer.reply.model if answer.reply else "", verification, confidence,
        answer.sources[0].score if answer.sources else None,
        answer.refusal.reason if answer.refusal else None,
    )


def _mark(value: bool | None) -> str:
    return "-" if value is None else ("yes" if value else "NO")


def _judged(row: CheckRow) -> str:
    """claims, verified, warnings, unsupported, uncited claims: the judge's view of one answer."""
    v = row.verification
    if v is None or not v.checks:
        return f"{'-':>7}{'-':>6}{'-':>6}{'-':>6}{'-':>6}"
    return "".join(f"{n:>{w}}" for n, w in (
        (len(v.checks), 7), (v.count("verified"), 6), (v.count("warning"), 6),
        (v.count("unsupported"), 6), (v.count("uncited"), 6),
    ))


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _scores(row: CheckRow) -> str:
    """retrieval, coverage, completeness and total confidence. A * marks an incomplete total."""
    c = row.confidence
    if c is None:
        return ""
    total = _number(c.total) + ("*" if c.incomplete and c.total is not None else "")
    return (f"{_number(row.retrieval):>7}{_number(c.coverage):>7}{_number(c.completeness):>7}"
            f"{total:>7}  {c.weakest or '-'}")


def print_check(rows: list[CheckRow]) -> None:
    verified = any(row.verification for row in rows)
    scored = any(row.confidence for row in rows)
    print(
        f"{'question':<34}{'declined':>9}{'in the 5':>9}{'cited holds':>12}{'bad nums':>9}{'no cites':>9}"
        + (f"{'claims':>7}{'ok':>6}{'warn':>6}{'bad':>6}{'nocit':>6}" if verified else "")
        + (f"{'retr':>7}{'cover':>7}{'compl':>7}{'total':>7}  weakest" if scored else "")
    )
    for row in rows:
        print(
            f"{row.id + ' ' + row.question[:29]:<34}{_mark(row.declined):>9}"
            f"{_mark(row.in_context):>9}{_mark(row.cited_holds):>12}"
            f"{len(row.invalid):>9}{'yes' if row.uncited else 'no':>9}"
            + (_judged(row) if verified else "")
            + (_scores(row) if scored else "")
        )
    answerable = [r for r in rows if r.answerable]
    others = [r for r in rows if not r.answerable]
    print(f"\nanswerable questions run: {len(answerable)}")
    if answerable:
        print(f"  answered (did not decline):       {sum(not r.declined for r in answerable)}")
        print(f"  answer among the 5 chunks:        {sum(bool(r.in_context) for r in answerable)}")
        print(f"  a cited chunk holds the answer:   {sum(bool(r.cited_holds) for r in answerable)}")
    print(f"  replies with citation numbers that match no chunk: {sum(bool(r.invalid) for r in rows)}")
    print(f"  answers that cite nothing:        {sum(r.uncited for r in rows)}")
    print("\nrefusals (no answer written):")
    for reason, label in (("low_retrieval", "before asking the model (best chunk not relevant enough)"),
                          ("model_declined", "by the model (it said the documents do not hold the answer)"),
                          ("unavailable", "because the answer service could not be used")):
        print(f"  {label + ':':<68}{sum(r.refusal == reason for r in rows)}")
    print(f"  answerable questions refused (a cost):                            {sum(r.answerable and r.declined for r in rows)}")
    print(f"  unanswerable questions answered (a risk):                         {sum(not r.answerable and not r.declined for r in rows)}")
    if verified:
        totals = [row.verification for row in rows if row.verification and row.verification.checks]
        print(f"\nclaims judged in {len(totals)} answers: {sum(len(v.checks) for v in totals)}")
        for status, label in (("verified", "verified (a cited chunk supports the claim)"),
                              ("warning", "warnings (only partly supported)"),
                              ("unsupported", "unsupported (no cited chunk supports it)"),
                              ("uncited", "claims with no citation"), ("unjudged", "not judged")):
            print(f"  {label + ':':<50}{sum(v.count(status) for v in totals)}")
        problems = [row.id for row in rows if row.verification and row.verification.error]
        if problems:
            print(f"  the judge could not be used for: {', '.join(problems)}")
        judges = sorted({row.verification.judge.model for row in rows if row.verification and row.verification.judge})
        print("  judged by: " + (", ".join(judges) or "nobody"))
    if scored:
        print("\nconfidence (0 to 1; * means a part was unknown and left out of the total):")
        answered = [r for r in rows if r.confidence and r.confidence.total is not None]
        if answered:
            low = min(answered, key=lambda r: r.confidence.total)
            high = max(answered, key=lambda r: r.confidence.total)
            print(f"  lowest total {low.confidence.total:.2f} ({low.id}), highest {high.confidence.total:.2f} ({high.id})")
        known = [r.retrieval for r in answerable if r.retrieval is not None]
        if known:
            print(f"  retrieval confidence of answerable questions: {min(known):.2f} to {max(known):.2f}")
        for row in others:
            print(f"  retrieval confidence of unanswerable {row.id}: {_number(row.retrieval)}")
        print("  This is not the chance that an answer is right; Phase 4 tests how well it separates good from bad.")
    for row in others:
        print(f"unanswerable {row.id}: {'declined, as it should' if row.declined else 'DID NOT DECLINE'}")
    print("Models that answered: " + (", ".join(sorted({r.model for r in rows if r.model})) or "none"))
    print("This does not judge whether answers are correct. A verdict is a judge model's opinion, not proof.")

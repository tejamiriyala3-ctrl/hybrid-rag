"""Step 11: one score for how far an answer can be trusted, built from three parts.

- retrieval confidence: the reranker's relevance score for the best chunk;
- citation coverage: the share of the answer's claims that the judge verified;
- answer completeness: the share of what the question asks that the answer addresses.

The total is a weighted average of the parts that are known, and the weakest part is
named. A part that could not be measured is left out and the total is marked
incomplete, never counted as zero or as full. The score orders answers and shows weak
spots. It is not a probability, and the weights are a starting point that Phase 4 can
test against the evaluation suite.
"""

from dataclasses import dataclass, field

from .pipeline import Answer
from .verify import Verification

WEIGHTS = {"retrieval": 0.4, "coverage": 0.4, "completeness": 0.2}
NAMES = {
    "retrieval": "retrieval confidence",
    "coverage": "citation coverage",
    "completeness": "answer completeness",
}


@dataclass(frozen=True)
class Confidence:
    retrieval: float | None
    coverage: float | None
    completeness: float | None
    total: float | None  # None for a declined answer, or when no part is known
    weakest: str | None  # the lowest known part: "retrieval", "coverage" or "completeness"
    incomplete: bool  # some part was unknown or left claims out
    details: dict[str, str] = field(default_factory=dict)  # a plain-words line for each part
    notes: list[str] = field(default_factory=list)

    def part(self, name: str) -> float | None:
        return getattr(self, name)


def completeness_score(parts: list[tuple[str, str]]) -> float:
    """The share of what the question asks that is addressed, with "partial" counting as half."""
    credit = {"addressed": 1.0, "partial": 0.5, "missing": 0.0}
    return sum(credit[status] for _, status in parts) / len(parts)


def compute_confidence(answer: Answer, verification: Verification | None) -> Confidence:
    retrieval = None
    details: dict[str, str] = {}
    notes: list[str] = []
    if answer.sources:
        retrieval = min(max(answer.sources[0].score, 0.0), 1.0)
        details["retrieval"] = "the best chunk's relevance score from the reranker"
    else:
        details["retrieval"] = "no chunks were retrieved"

    if answer.declined:
        notes.append("the answer declined, so there is no total")
        return Confidence(retrieval, None, None, None, None, False, details, notes)

    coverage = completeness = None
    unjudged_claims = 0
    if verification is None:
        details["coverage"] = "not checked"
        details["completeness"] = "not checked"
    else:
        if verification.error:
            details["coverage"] = f"the judge could not be used: {verification.error}"
        elif not verification.checks:
            details["coverage"] = "the answer has no claims to check"
        else:
            judged = [c for c in verification.checks if c.status != "unjudged"]
            unjudged_claims = len(verification.checks) - len(judged)
            if judged:
                verified = sum(c.status == "verified" for c in judged)
                coverage = verified / len(judged)
                extras = [
                    f"{n} {label}"
                    for n, label in (
                        (sum(c.status == "warning" for c in judged), "warning"),
                        (sum(c.status == "unsupported" for c in judged), "unsupported"),
                        (sum(c.status == "uncited" for c in judged), "uncited"),
                    )
                    if n
                ]
                details["coverage"] = f"{verified} of {len(judged)} claims verified" + (
                    f" ({', '.join(extras)})" if extras else ""
                )
            else:
                details["coverage"] = "no claim could be judged"
            if unjudged_claims:
                notes.append(f"{unjudged_claims} claims were not judged and are left out")
        if verification.parts:
            parts = [(p.text, p.status) for p in verification.parts]
            completeness = completeness_score(parts)
            addressed = sum(status == "addressed" for _, status in parts)
            details["completeness"] = f"{addressed} of {len(parts)} parts of the question fully addressed"
        else:
            details["completeness"] = (
                "the judge did not say" if verification.completeness_asked else "not checked"
            )

    known = {name: value for name, value in
             (("retrieval", retrieval), ("coverage", coverage), ("completeness", completeness))
             if value is not None}
    if not known:
        return Confidence(retrieval, coverage, completeness, None, None, True, details, notes)
    weight = sum(WEIGHTS[name] for name in known)
    total = sum(WEIGHTS[name] * value for name, value in known.items()) / weight
    weakest = min(known, key=lambda name: (known[name], list(WEIGHTS).index(name)))
    incomplete = len(known) < len(WEIGHTS) or unjudged_claims > 0
    if len(known) < len(WEIGHTS):
        missing = ", ".join(NAMES[n] for n in WEIGHTS if n not in known)
        notes.append(f"not known: {missing}, so the total uses only the other parts")
    return Confidence(retrieval, coverage, completeness, total, weakest, incomplete, details, notes)


def _value(number: float | None) -> str:
    return "unknown" if number is None else f"{number:.2f}"


def format_confidence(confidence: Confidence) -> str:
    if confidence.total is None:
        head = "Confidence: no total"
    else:
        head = f"Confidence: {confidence.total:.2f}" + (" (incomplete)" if confidence.incomplete else "")
    lines = [head]
    if confidence.weakest:
        lines.append(
            f"  weakest part: {NAMES[confidence.weakest]} ({confidence.part(confidence.weakest):.2f})"
        )
    for name in WEIGHTS:
        value = confidence.part(name)
        detail = confidence.details.get(name, "")
        lines.append(f"  {NAMES[name]:<22}{_value(value):>8}   {detail}")
    lines.extend(f"  note: {note}" for note in confidence.notes)
    lines.append("  This orders answers and shows weak spots. It is not the chance that the answer is right.")
    return "\n".join(lines)

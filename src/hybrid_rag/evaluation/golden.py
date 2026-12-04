"""Checking and listing the golden question set.

    python -m hybrid_rag.evaluation.golden --validate     # is the file sound?
    python -m hybrid_rag.evaluation.golden --list         # a readable list, for review

The check needs no API. It makes sure every question has what Step 14 will need
(an answer, key points, evidence that can be found exactly once), that the planned
number of questions of each kind and split is there, and that retrieval could in
principle find every piece of evidence (some chunk holds at least half of it).
"""

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..chunking.models import Document
from ..chunking.pipeline import load_documents
from ..jsonl import read_jsonl
from .questions import CATEGORIES, SPLITS, Question, is_hit, load_questions, locate_groups, select

QUESTIONS = Path("evaluation/golden.jsonl")

# The planned set: 60 questions, 20 of them held out as the test split.
PLAN_TOTAL = {"lookup": 32, "multi-hop": 10, "no-answer": 9, "ambiguous": 9}
PLAN_TEST = {"lookup": 10, "multi-hop": 4, "no-answer": 3, "ambiguous": 3}


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)  # (category, split) -> number
    pages: dict[str, set[int]] = field(default_factory=dict)  # file -> pages holding evidence


def page_of(document: Document, position: int) -> int | None:
    for section in document.sections:
        if section.start <= position < section.end:
            return section.page_number
    return None


def validate(
    questions: list[Question],
    documents: dict[str, Document],
    chunks: dict[str, list[dict]] | None = None,
    plan: bool = True,
) -> Report:
    report = Report()
    problem = report.problems.append
    seen: set[str] = set()
    texts: set[str] = set()
    for q in questions:
        if q.id in seen:
            problem(f"{q.id}: the id is used twice")
        seen.add(q.id)
        if q.question.strip().lower() in texts:
            problem(f"{q.id}: the same question is already in the set")
        texts.add(q.question.strip().lower())
        report.counts[q.category, q.split] += 1

        if not (q.golden_answer or "").strip():
            problem(f"{q.id}: no golden answer")
        if q.category == "no-answer":
            if q.evidence or q.expected:
                problem(f"{q.id}: a no-answer question must have no evidence")
            continue
        if not q.key_points:
            problem(f"{q.id}: no key points")
        if not q.evidence:
            problem(f"{q.id}: no evidence")
            continue
        if q.category in ("multi-hop", "ambiguous") and len(q.evidence) < 2:
            problem(f"{q.id}: a {q.category} question needs at least 2 evidence groups")

        try:
            groups = locate_groups(documents, q)
        except ValueError as error:
            problem(str(error))
            continue
        places = set()
        for group in groups:
            for span in group:
                page = page_of(documents[span.source_file], span.start)
                places.add((span.source_file, page))
                report.pages.setdefault(span.source_file, set()).add(page)
                for strategy, strategy_chunks in (chunks or {}).items():
                    if not any(is_hit(chunk, span) for chunk in strategy_chunks):
                        problem(f"{q.id}: no {strategy} chunk holds half of '{documents[span.source_file].text[span.start:span.end][:50]}...', so it can never be found")
        if q.category == "multi-hop" and len(places) < 2:
            problem(f"{q.id}: a multi-hop question needs evidence on at least 2 different pages")

    if plan:
        for category in CATEGORIES:
            total = sum(report.counts[category, split] for split in SPLITS)
            if total != PLAN_TOTAL[category]:
                problem(f"{category}: {total} questions, the plan has {PLAN_TOTAL[category]}")
            if report.counts[category, "test"] != PLAN_TEST[category]:
                problem(f"{category}: {report.counts[category, 'test']} test questions, the plan has {PLAN_TEST[category]}")
    return report


def load_chunks(data_dir: Path) -> dict[str, list[dict]]:
    return {
        path.stem: read_jsonl(path) for path in sorted((data_dir / "chunks").glob("*.jsonl"))
    }


def format_report(report: Report, documents: dict[str, Document]) -> str:
    lines = [f"{'':<12}{'dev':>6}{'test':>6}{'total':>7}"]
    for category in CATEGORIES:
        dev, test = report.counts[category, "dev"], report.counts[category, "test"]
        lines.append(f"{category:<12}{dev:>6}{test:>6}{dev + test:>7}")
    dev = sum(report.counts[c, "dev"] for c in CATEGORIES)
    test = sum(report.counts[c, "test"] for c in CATEGORIES)
    lines.append(f"{'all':<12}{dev:>6}{test:>6}{dev + test:>7}")
    lines.append("\nPages holding evidence:")
    for name, document in documents.items():
        total = len({s.page_number for s in document.sections})
        covered = sorted(p for p in report.pages.get(name, ()) if p is not None)
        lines.append(f"  {name}: {len(covered)} of {total} pages")
    return "\n".join(lines)


def format_question(q: Question) -> str:
    lines = [f"{q.id}  [{q.category}, {q.split}]" + (f"  tags: {', '.join(q.tags)}" if q.tags else ""),
             f"  Q: {q.question}", f"  A: {q.golden_answer}"]
    lines.extend(f"     - {point}" for point in q.key_points)
    for number, group in enumerate(q.evidence, 1):
        label = f"evidence {number}" if len(q.evidence) > 1 else "evidence"
        lines.append(f"  {label}: " + "  OR  ".join(f"{f}: \"{s}\"" for f, s in group))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.evaluation.golden", description="Check or list the golden questions."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate", action="store_true", help="check the file against the plan")
    mode.add_argument("--list", action="store_true", help="print every question for review")
    parser.add_argument("--partial", action="store_true", help="with --validate: do not check the planned counts")
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all", help="with --list")
    parser.add_argument("--category", choices=CATEGORIES, help="with --list")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        questions = load_questions(args.questions)
        documents = {d.source_file: d for d in load_documents(args.data_dir)}
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.list:
        shown = select(questions, args.split)
        if args.category:
            shown = [q for q in shown if q.category == args.category]
        print("\n\n".join(format_question(q) for q in shown))
        print(f"\n{len(shown)} questions")
        return 0

    report = validate(questions, documents, load_chunks(args.data_dir), plan=not args.partial)
    print(format_report(report, documents))
    if report.problems:
        print(f"\n{len(report.problems)} problems:")
        print("\n".join(f"  - {p}" for p in report.problems))
        return 1
    print("\nThe golden set is sound.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

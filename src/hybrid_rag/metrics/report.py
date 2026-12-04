"""Step 14: printing a run, saving it, and comparing it with the previous one.

A run is saved as JSON in `evaluation/runs/`, with the settings it used. A comparison
only uses runs of the same split, mode and chunking strategy, and only the questions
both runs scored, so a change in the numbers is a change in the pipeline and not in
the question list.
"""

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .suite import QuestionResult, result_from_dict, result_to_dict, summarise

METRICS = (
    ("recall", "evidence found"), ("mrr", "MRR of first evidence"), ("correctness", "correctness"),
    ("faithfulness", "faithfulness"), ("citation_accuracy", "citation accuracy"),
)


@dataclass
class Run:
    path: Path
    meta: dict
    results: list[QuestionResult]


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def save_run(runs_dir: Path, meta: dict, results: list[QuestionResult], label: str = "") -> Path:
    """Write a run to a new file, which is replaced only once complete."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = "_".join(part for part in (stamp, meta["split"], meta["mode"], meta["strategy"], label) if part)
    path = runs_dir / f"{name}.json"
    extra = 1
    while path.exists():  # two runs in the same second must not replace each other
        extra += 1
        path = runs_dir / f"{name}_{extra}.json"
    temporary = path.with_suffix(".tmp")
    document = {"meta": {**meta, "created": datetime.now().isoformat(timespec="seconds")},
                "results": [result_to_dict(r) for r in results]}
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)
    return path


def load_run(path: Path) -> Run:
    document = json.loads(path.read_text(encoding="utf-8"))
    return Run(path, document["meta"], [result_from_dict(row) for row in document["results"]])


def runs_like(runs_dir: Path, meta: dict) -> list[Run]:
    """Saved runs of the same split, mode and strategy, oldest first."""
    found = []
    for path in sorted(runs_dir.glob("*.json")) if runs_dir.is_dir() else []:
        try:
            run = load_run(path)
        except (ValueError, KeyError, TypeError):
            continue
        if all(run.meta.get(key) == meta[key] for key in ("split", "mode", "strategy")):
            found.append(run)
    return found


def _outcome(r: QuestionResult) -> str:
    if r.refused:
        return "REFUSED" if r.answerable else "refused"
    return "answered" if r.answerable else "ANSWERED"


def print_questions(results: list[QuestionResult], full: bool) -> None:
    head = f"{'id':<6}{'category':<11}{'evidence':>9}{'rank':>6}{'best':>7}  {'outcome':<9}"
    if full:
        head += f"{'correct':>8}{'faithful':>9}{'cited ok':>9}  flags"
    print(head)
    for r in results:
        line = (
            f"{r.id:<6}{r.category:<11}"
            f"{(f'{r.groups_found}/{r.groups_total}' if r.groups_total else '-'):>9}"
            f"{(r.first_rank or '-'):>6}{_number(r.best_score):>7}  {_outcome(r):<9}"
        )
        if full:
            flags = []
            if r.contradiction:
                flags.append("contradicts")
            if r.claims_ungrounded:
                flags.append(f"{r.claims_ungrounded} ungrounded")
            if r.uncited_claims:
                flags.append(f"{r.uncited_claims} uncited")
            if r.error:
                flags.append("judge failed")
            line += f"{_number(r.correctness):>8}{_number(r.faithfulness):>9}{_number(r.citation_accuracy):>9}  " + ", ".join(flags)
        print(line)


def print_summary(results: list[QuestionResult], full: bool) -> None:
    summary = summarise(results)
    print(f"\n{'answerable questions':<22}{'n':>3}{'evidence':>10}{'all found':>10}{'MRR':>6}{'refused':>8}", end="")
    print(f"{'correct':>9}{'fully':>7}{'faithful':>9}{'cited ok':>9}" if full else "")
    for name in ("answerable", "lookup", "multi-hop", "ambiguous"):
        if name not in summary:
            continue
        s = summary[name]
        line = (f"{name:<22}{s['questions']:>3}{_number(s['recall']):>10}{_number(s['all_evidence']):>10}"
                f"{_number(s['mrr']):>6}{s['refused']:>8}")
        if full:
            line += (f"{_number(s['correctness']):>9}{_number(s['fully_correct']):>7}"
                     f"{_number(s['faithfulness']):>9}{_number(s['citation_accuracy']):>9}")
        print(line)
    if "no-answer" in summary:
        s = summary["no-answer"]
        mode = "refused" if full else "the gate would refuse"
        print(f"\nno-answer questions: {s['refused']} of {s['questions']} {mode}; "
              f"{s['answered']} answered (a risk)"
              + (f"; highest best score {s['best_score_max']:.2f}" if s["best_score_max"] is not None else ""))
    if full and "answerable" in summary:
        s = summary["answerable"]
        print(f"answers with a claim the five chunks do not support: {s['answers_with_ungrounded_claim']}; "
              f"answers contradicting the golden answer: {s['contradictions']}; "
              f"left out of the averages because the judge gave no grade: correctness {s['ungraded']}, "
              f"faithfulness {s['faithfulness_unknown']}, citation accuracy {s['citation_unknown']} answers")
    print("\nevidence = share of the required evidence groups found in the five chunks shown to the answer model."
          "\nall found = questions where every group was found. correct = share of key points stated (a refusal of an"
          "\nanswerable question counts 0). fully = every key point, no contradiction. faithful = share of claims the five"
          "\nchunks support. cited ok = share of claims whose cited chunk supports them. '-' means nothing could be graded.")


def print_comparison(results: list[QuestionResult], previous: Run) -> None:
    shared = {r.id for r in results} & {r.id for r in previous.results}
    when = previous.meta.get("created", "an earlier time")
    print(f"\nCompared with the run of {when} ({previous.path.name}), on {len(shared)} questions both scored"
          f" (this run {len(results)}, earlier {len(previous.results)}).")
    if not shared:
        print("  No questions in common, so nothing can be compared.")
        return
    if len(shared) < max(len(results), len(previous.results)):
        print("  The runs cover different questions, so only the shared ones are compared.")
    if not previous.meta.get("complete", True):
        print("  The earlier run stopped early.")
    now = summarise([r for r in results if r.id in shared])
    before = summarise([r for r in previous.results if r.id in shared])
    full = previous.meta.get("mode") == "full"
    for name in ("answerable", "lookup", "multi-hop", "ambiguous"):
        if name not in now or name not in before:
            continue
        pieces = []
        for key, label in METRICS:
            if key in ("correctness", "faithfulness", "citation_accuracy") and not full:
                continue
            a, b = before[name][key], now[name][key]
            if a is None or b is None:
                pieces.append(f"{label} {_number(a)} -> {_number(b)}")
            else:
                pieces.append(f"{label} {a:.2f} -> {b:.2f} ({b - a:+.2f})")
        print(f"  {name:<11}" + "; ".join(pieces))
    if "no-answer" in now and "no-answer" in before:
        print(f"  no-answer   refused {before['no-answer']['refused']} -> {now['no-answer']['refused']} "
              f"of {now['no-answer']['questions']}")
    print("  With so few questions a change of one question moves a number a lot: read small differences as noise.")

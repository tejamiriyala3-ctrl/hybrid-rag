"""Step 15: comparing the chunking strategies on the saved Step 14 runs.

No question is asked and no request is made here. The report reads the runs that
`python -m hybrid_rag.metrics --strategy <name>` saved, one strategy at a time, so
the expensive full runs can be spread over several days with `--only`: for each
strategy the latest saved result of every question is used. Only the questions that
all strategies have been scored on are compared.

With few questions a gap of a few points is noise, so every difference comes with
per-question wins, ties and losses and a bootstrap range, and counts as a real
difference only when that range excludes zero. The decision rule is written here,
before any numbers are seen: compare on correctness, then faithfulness, then
retrieval relevance (retrieval relevance then MRR for a retrieval-only comparison),
and the first metric with a clear difference decides between two strategies. If no
metric separates the best ones, the cheaper one wins (fewer characters sent to the
answer model).
"""

import argparse
import random
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path

from ..chunking import STRATEGIES
from ..evaluation import SPLITS, held_out_notice
from ..evaluation.golden import load_chunks
from .report import Run, runs_like
from .suite import QuestionResult, summarise

REPORTS = Path("evaluation/reports")
RULES = {"full": ("correctness", "faithfulness", "recall"), "retrieval": ("recall", "mrr")}
NAMES = {
    "recall": "evidence found", "mrr": "MRR of first evidence", "correctness": "correctness",
    "faithfulness": "faithfulness", "citation_accuracy": "citation accuracy",
    "context_chars": "characters shown to the model",
}
BOOTSTRAPS = 2000
MIN_PAIRS = 5  # fewer questions than this give no range worth reading


class CompareError(ValueError):
    """The comparison cannot be made. The message says what to run."""


@dataclass
class Strategy:
    name: str
    results: dict[str, QuestionResult]  # question id -> the latest saved result
    runs: list[Run]


def gather(runs_dir: Path, split: str, mode: str, names: list[str]) -> list[Strategy]:
    found = []
    for name in names:
        runs = runs_like(runs_dir, {"split": split, "mode": mode, "strategy": name})
        if not runs:
            flag = " --retrieval-only" if mode == "retrieval" else ""
            raise CompareError(
                f"no saved {mode} run of the '{name}' strategy on the {split} split. Run:  "
                f".venv/bin/python -m hybrid_rag.metrics --strategy {name} --split {split}{flag}"
            )
        results: dict[str, QuestionResult] = {}
        for run in runs:  # oldest first, so a later result replaces an earlier one
            results.update({r.id: r for r in run.results})
        found.append(Strategy(name, results, runs))
    return found


def value(result: QuestionResult, metric: str) -> float | None:
    """One number of one question, None when it is unknown or does not apply."""
    if metric == "context_chars":
        return None if result.context_chars is None else float(result.context_chars)
    if not result.answerable:
        return None
    if metric == "recall":
        return result.recall
    if metric == "mrr":
        return 1 / result.first_rank if result.first_rank else 0.0
    if metric == "correctness":
        return result.correctness
    if metric in ("faithfulness", "citation_accuracy"):
        return None if result.refused else getattr(result, metric)
    raise ValueError(metric)


@dataclass(frozen=True)
class Difference:
    metric: str
    first: str
    second: str
    n: int  # questions where both have a value
    mean: float | None  # first minus second
    low: float | None
    high: float | None
    wins: int
    ties: int
    losses: int

    @property
    def clear(self) -> str | None:
        """Which strategy is ahead, only when the range excludes zero and there are enough questions."""
        if self.n < MIN_PAIRS or self.low is None or self.high is None:
            return None
        if self.low > 0:
            return self.first
        if self.high < 0:
            return self.second
        return None


def difference(first: Strategy, second: Strategy, ids: list[str], metric: str) -> Difference:
    gaps = []
    for question in ids:
        a, b = value(first.results[question], metric), value(second.results[question], metric)
        if a is not None and b is not None:
            gaps.append(a - b)
    if not gaps:
        return Difference(metric, first.name, second.name, 0, None, None, None, 0, 0, 0)
    chance = random.Random(15)  # a fixed seed: the same runs always give the same report
    means = sorted(
        sum(chance.choice(gaps) for _ in gaps) / len(gaps) for _ in range(BOOTSTRAPS)
    )
    low, high = means[int(0.025 * BOOTSTRAPS)], means[int(0.975 * BOOTSTRAPS) - 1]
    return Difference(
        metric, first.name, second.name, len(gaps), sum(gaps) / len(gaps), low, high,
        sum(g > 1e-9 for g in gaps), sum(abs(g) <= 1e-9 for g in gaps), sum(g < -1e-9 for g in gaps),
    )


@dataclass(frozen=True)
class Decision:
    winner: str
    reason: str
    by_cost: bool  # no metric separated the leaders, so the cheaper one was chosen
    pairs: dict[tuple[str, str], tuple[str | None, str | None]]  # (a, b) -> (winner or None, deciding metric)
    cost: dict[str, float | None]  # mean characters shown to the model


def mean_cost(strategy: Strategy, ids: list[str]) -> float | None:
    known = [value(strategy.results[q], "context_chars") for q in ids]
    known = [k for k in known if k is not None]
    return sum(known) / len(known) if known else None


def decide(strategies: list[Strategy], ids: list[str], rule: tuple[str, ...]) -> Decision:
    by_name = {s.name: s for s in strategies}
    pairs: dict[tuple[str, str], tuple[str | None, str | None]] = {}
    points = {s.name: 0 for s in strategies}
    for a, b in combinations(strategies, 2):
        outcome: tuple[str | None, str | None] = (None, None)
        for metric in rule:
            ahead = difference(a, b, ids, metric).clear
            if ahead:
                outcome = (ahead, metric)
                points[ahead] += 1
                break
        pairs[a.name, b.name] = outcome
    best = max(points.values())
    leaders = [name for name, p in points.items() if p == best]
    cost = {s.name: mean_cost(s, ids) for s in strategies}
    if len(leaders) == 1:
        name = leaders[0]
        beaten = [other for (x, y), (w, _) in pairs.items() if w == name for other in (x, y) if other != name]
        return Decision(name, f"it is clearly ahead of {', '.join(beaten) or 'nobody'}", False, pairs, cost)
    unknown = [n for n in leaders if cost[n] is None]
    tied = ", ".join(sorted(leaders))
    if unknown:
        return Decision(
            "none", f"no metric clearly separates {tied}, and the text shown to the model is unknown for "
            f"{', '.join(unknown)} (run it again with the current code)", False, pairs, cost,
        )
    name = min(leaders, key=lambda n: cost[n])
    return Decision(name, f"no metric clearly separates {tied}, so the one that shows the model the least text is chosen", True, pairs, cost)


# --- the report ---


def _n(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def chunk_statistics(data_dir: Path, names: list[str]) -> str:
    try:
        chunks = load_chunks(data_dir)
    except OSError:
        chunks = {}
    rows = []
    for name in names:
        sizes = [len(c["text"]) for c in chunks.get(name, [])]
        rows.append([name, str(len(sizes)) if sizes else "-", _n(statistics.mean(sizes), 0) if sizes else "-",
                     _n(statistics.median(sizes), 0) if sizes else "-", str(max(sizes)) if sizes else "-"])
    return _table(["strategy", "chunks", "mean characters", "median", "longest"], rows)


def build_report(
    strategies: list[Strategy], ids: list[str], split: str, mode: str, data_dir: Path
) -> tuple[str, Decision]:
    rule = RULES[mode]
    decision = decide(strategies, ids, rule)
    names = [s.name for s in strategies]
    shared = {s.name: [s.results[q] for q in ids] for s in strategies}
    summaries = {name: summarise(results) for name, results in shared.items()}
    answerable = sum(r.answerable for r in shared[names[0]])
    lines = [
        f"# Chunking strategy comparison ({split} split, {'full pipeline' if mode == 'full' else 'retrieval only'})",
        "",
        f"Made {datetime.now():%Y-%m-%d %H:%M}. Strategies: {', '.join(names)}. "
        f"Questions scored under every strategy: {len(ids)} ({answerable} answerable, {len(ids) - answerable} with no answer).",
        "Source: saved runs in `evaluation/runs/` (the latest saved result of each question). "
        "No question was asked to make this report.",
        "",
        "## Decision rule (fixed before any numbers were looked at)",
        f"Compare each pair of strategies on {', then '.join(NAMES[m] for m in rule)}. The first metric where one is "
        "ahead by a range that excludes zero (bootstrap, 95 percent) decides that pair. The strategy that wins the "
        "most pairs wins. If nothing separates the leaders, the one that shows the answer model the least text wins.",
        "",
        "## Chunk statistics",
        chunk_statistics(data_dir, names),
        "",
    ]
    by_name = {s.name: s for s in strategies}

    def cost_of(name: str, group: str) -> float | None:
        """Mean characters shown to the model over the answerable questions of a group."""
        members = [r.id for r in shared[names[0]] if r.answerable and (group == "answerable" or r.category == group)]
        return mean_cost(by_name[name], members)

    for group in ("answerable", "lookup", "multi-hop", "ambiguous"):
        if not all(group in summaries[n] for n in names):
            continue
        lines += [f"## {group.capitalize()} questions ({summaries[names[0]][group]['questions']})"]
        if mode == "full":
            head = ["strategy", "evidence found", "all found", "MRR", "refused", "correct", "fully correct",
                    "faithful", "cited ok", "characters shown"]
            body = [[n, *(_n(summaries[n][group][k]) for k in
                          ("recall", "all_evidence", "mrr")), str(summaries[n][group]["refused"]),
                     *(_n(summaries[n][group][k]) for k in
                       ("correctness", "fully_correct", "faithfulness", "citation_accuracy")),
                     _n(cost_of(n, group), 0)]
                    for n in names]
        else:
            head = ["strategy", "evidence found", "all found", "MRR", "gate would refuse", "characters shown"]
            body = [[n, *(_n(summaries[n][group][k]) for k in ("recall", "all_evidence", "mrr")),
                     str(summaries[n][group]["refused"]),
                     _n(cost_of(n, group), 0)]
                    for n in names]
        lines += [_table(head, body), ""]
    if all("no-answer" in summaries[n] for n in names):
        lines += [f"## Questions with no answer ({summaries[names[0]]['no-answer']['questions']})",
                  _table(["strategy", "refused" if mode == "full" else "gate would refuse", "answered (a risk)",
                          "highest best score"],
                         [[n, str(summaries[n]["no-answer"]["refused"]), str(summaries[n]["no-answer"]["answered"]),
                           _n(summaries[n]["no-answer"]["best_score_max"])] for n in names]), ""]
    lines += ["## Differences between strategies (first minus second)",
              "A range that includes 0 means the difference could be noise. W/T/L = questions the first strategy "
              "won, tied and lost.", ""]
    rows = []
    for a, b in combinations(strategies, 2):
        for metric in (*rule, *(("citation_accuracy",) if mode == "full" else ())):
            d = difference(a, b, ids, metric)
            verdict = d.clear or "tie (within noise)" if d.n >= MIN_PAIRS else "too few questions"
            rows.append([f"{a.name} vs {b.name}", NAMES[metric], str(d.n),
                         "-" if d.mean is None else f"{d.mean:+.3f}",
                         "-" if d.low is None else f"{d.low:+.3f} to {d.high:+.3f}",
                         f"{d.wins}/{d.ties}/{d.losses}", verdict])
    lines += [_table(["pair", "metric", "questions", "difference", "range", "W/T/L", "ahead"], rows), ""]
    if decision.winner == "none":
        lines += ["## Verdict", f"**No strategy is chosen**: {decision.reason}.", ""]
    elif decision.by_cost:
        lines += ["## Verdict",
                  f"**No strategy is clearly better on quality.** By the rule, the cheapest wins: **{decision.winner}** "
                  f"({decision.reason}). This is a tie broken by cost, not a quality win.", ""]
    else:
        lines += ["## Verdict", f"**{decision.winner}** wins: {decision.reason}.", ""]
    for (a, b), (ahead, metric) in decision.pairs.items():
        lines.append(f"- {a} vs {b}: " + (f"{ahead} ahead on {NAMES[metric]}" if ahead else "no metric clearly separates them"))
    lines += ["", "## Read this before using the numbers"]
    cautions = [
        f"{answerable} answerable questions give rough numbers: one question moves a percentage by several points. A tie means "
        "the questions could not tell the strategies apart, not that they are the same.",
        "A hit is judged by position: a chunk counts when it holds at least half of the evidence snippet. That favours "
        "larger chunks, which is why the characters shown to the model are reported next to every result.",
    ]
    models = {s.name: sorted({r.answer_model for r in (s.results[q] for q in ids) if r.answer_model}) for s in strategies}
    judges = {s.name: sorted({r.judge_model for r in (s.results[q] for q in ids) if r.judge_model}) for s in strategies}
    if mode == "full":
        cautions.append("Answered by: " + "; ".join(f"{n}: {', '.join(m) or 'nobody'}" for n, m in models.items())
                        + ". Judged by: " + "; ".join(f"{n}: {', '.join(m) or 'nobody'}" for n, m in judges.items()) + ".")
        if len({tuple(m) for m in models.values()}) > 1 or len({tuple(m) for m in judges.values()}) > 1:
            cautions.append("WARNING: different models answered or judged under different strategies (the free chain "
                            "falls back to another model when one is busy). Some of the difference may come from the "
                            "model, not the chunking.")
    settings = {(run.meta.get("dense_weight"), run.meta.get("threshold"), run.meta.get("reranker"),
                 run.meta.get("embedding_model")) for s in strategies for run in s.runs}
    if len(settings) > 1:
        cautions.append("WARNING: the saved runs used different settings (dense weight, refusal threshold, reranker or "
                        "embedding model), so they are not fully comparable.")
    unjudged = sum(r.error is not None for s in strategies for r in (s.results[q] for q in ids))
    if mode == "full" and unjudged:
        cautions.append(f"{unjudged} answers could not be graded by the judge and are left out of the averages.")
    lines += [f"- {c}" for c in cautions]
    return "\n".join(lines) + "\n", decision


def common_ids(strategies: list[Strategy]) -> list[str]:
    ids = set.intersection(*(set(s.results) for s in strategies))
    return sorted(ids)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.metrics.compare",
        description="Compare the chunking strategies on the saved Step 14 runs (no question is asked).",
    )
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--mode", choices=("full", "retrieval"), default="full",
                        help="compare full runs (correctness and so on) or retrieval-only runs")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--runs-dir", type=Path, default=Path("evaluation/runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=REPORTS)
    parser.add_argument("--no-save", action="store_true", help="only print the report")
    args = parser.parse_args()
    try:
        if len(args.strategies) < 2:
            raise CompareError("give at least two strategies to compare")
        if args.split == "test":
            print(held_out_notice("test"), file=sys.stderr)
            try:
                if input("Type  test  to continue: ").strip() != "test":
                    print("Not run.", file=sys.stderr)
                    return 1
            except EOFError:
                print("Not run.", file=sys.stderr)
                return 1
        strategies = gather(args.runs_dir, args.split, args.mode, args.strategies)
        ids = common_ids(strategies)
        if not ids:
            raise CompareError("the saved runs have no question in common, so nothing can be compared")
        report, _ = build_report(strategies, ids, args.split, args.mode, args.data_dir)
    except (CompareError, OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(report)
    if not args.no_save:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        path = args.report_dir / f"chunking_comparison_{args.split}_{args.mode}_{datetime.now():%Y%m%d-%H%M%S}.md"
        path.write_text(report, encoding="utf-8")
        print(f"saved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

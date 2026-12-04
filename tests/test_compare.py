"""Step 15: comparing chunking strategies from saved runs, with no request made."""

import socket
import sys

import pytest

from hybrid_rag.metrics import compare as compare_command
from hybrid_rag.metrics.compare import (
    CompareError,
    build_report,
    common_ids,
    decide,
    difference,
    gather,
)
from hybrid_rag.metrics.report import save_run
from hybrid_rag.metrics.suite import QuestionResult

IDS = [f"g{n:02d}" for n in range(1, 13)]


def result(id, correctness=1.0, found=1, chars=3000, answered_by="writer/a", judged_by="judge/a", category="lookup"):
    return QuestionResult(
        id, category, "dev", True, False, None, 0.8, found, 1, 1 if found else None,
        correctness=correctness, faithfulness=1.0, citation_accuracy=1.0, claims=2, judged=True,
        answer_model=answered_by, judge_model=judged_by, context_chars=chars,
    )


def no_answer(id="n01", refused=True, chars=3000):
    return QuestionResult(id, "no-answer", "dev", False, refused, "low_retrieval" if refused else None,
                          0.05, 0, 0, None, context_chars=chars)


def save(runs, strategy, results, mode="full", **meta):
    base = {"split": "dev", "mode": mode, "strategy": strategy, "complete": True, "dense_weight": 0.7,
            "threshold": 0.38, "reranker": "rr", "embedding_model": "emb"}
    return save_run(runs, {**base, **meta}, results, label=meta.pop("label", ""))


@pytest.fixture
def runs(tmp_path):
    return tmp_path / "runs"


def fill(runs, scores, **kw):
    """Save one full run per strategy; `scores` maps a strategy to a function id -> correctness."""
    for strategy, score in scores.items():
        options = kw.get(strategy, {})
        save(runs, strategy, [result(q, correctness=score(q), **options) for q in IDS]
             + [no_answer(chars=options.get("chars", 3000))])


def test_a_clear_gap_decides_a_pair_and_a_small_one_is_a_tie(runs):
    fill(runs, {
        "fixed": lambda q: 1.0,
        "structure": lambda q: 0.0 if q in IDS[:6] else 1.0,  # worse on half the questions
        "semantic": lambda q: 0.0 if q == IDS[0] else 1.0,  # worse on one question
    })
    strategies = gather(runs, "dev", "full", ["fixed", "structure", "semantic"])
    ids = common_ids(strategies)
    by = {s.name: s for s in strategies}
    clear = difference(by["fixed"], by["structure"], ids, "correctness")
    assert clear.clear == "fixed" and (clear.wins, clear.ties, clear.losses) == (6, 6, 0)
    small = difference(by["fixed"], by["semantic"], ids, "correctness")
    assert small.clear is None and small.n == 12
    decision = decide(strategies, ids, ("correctness", "faithfulness", "recall"))
    # structure loses to both; fixed and semantic cannot be told apart, so cost breaks that tie
    assert decision.pairs["fixed", "structure"] == ("fixed", "correctness")
    assert decision.pairs["structure", "semantic"] == ("semantic", "correctness")
    assert decision.pairs["fixed", "semantic"] == (None, None)
    assert decision.winner in ("fixed", "semantic") and decision.by_cost


def test_the_same_report_comes_from_the_same_runs_every_time(runs):
    fill(runs, {"fixed": lambda q: 1.0, "structure": lambda q: 0.5 if q in IDS[:4] else 1.0})
    strategies = gather(runs, "dev", "full", ["fixed", "structure"])
    ids = common_ids(strategies)
    a = difference(strategies[0], strategies[1], ids, "correctness")
    b = difference(strategies[0], strategies[1], ids, "correctness")
    assert (a.low, a.high) == (b.low, b.high)


def test_when_nothing_separates_the_strategies_the_cheaper_one_is_chosen_and_the_report_says_so(runs):
    fill(runs, {"fixed": lambda q: 1.0, "structure": lambda q: 1.0, "semantic": lambda q: 1.0},
         fixed={"chars": 4000}, structure={"chars": 3200}, semantic={"chars": 3100})
    strategies = gather(runs, "dev", "full", ["fixed", "structure", "semantic"])
    report, decision = build_report(strategies, common_ids(strategies), "dev", "full", runs)
    assert decision.winner == "semantic" and decision.by_cost
    assert "No strategy is clearly better on quality" in report and "a tie broken by cost" in report


def test_no_winner_is_chosen_by_cost_when_a_cost_is_unknown(runs):
    fill(runs, {"fixed": lambda q: 1.0, "structure": lambda q: 1.0}, structure={"chars": None})
    strategies = gather(runs, "dev", "full", ["fixed", "structure"])
    report, decision = build_report(strategies, common_ids(strategies), "dev", "full", runs)
    assert decision.winner == "none" and "unknown for structure" in report


def test_runs_saved_on_different_days_are_merged_and_the_latest_result_of_a_question_wins(runs):
    save(runs, "fixed", [result(q, correctness=0.0) for q in IDS[:6]])  # a first day, the first half, badly
    save(runs, "fixed", [result(q, correctness=1.0) for q in IDS[6:]])  # a second day, the other half
    save(runs, "fixed", [result(IDS[0], correctness=1.0)])  # one question run again
    save(runs, "structure", [result(q) for q in IDS])
    strategies = gather(runs, "dev", "full", ["fixed", "structure"])
    fixed = strategies[0]
    assert sorted(fixed.results) == IDS and fixed.results[IDS[0]].correctness == 1.0
    assert fixed.results[IDS[1]].correctness == 0.0 and len(fixed.runs) == 3


def test_only_the_questions_every_strategy_was_scored_on_are_compared(runs):
    save(runs, "fixed", [result(q) for q in IDS])
    save(runs, "structure", [result(q) for q in IDS[:8]])
    strategies = gather(runs, "dev", "full", ["fixed", "structure"])
    ids = common_ids(strategies)
    assert ids == sorted(IDS[:8])
    report, _ = build_report(strategies, ids, "dev", "full", runs)
    assert "Questions scored under every strategy: 8" in report


def test_a_strategy_with_no_saved_run_says_which_command_makes_one(runs):
    save(runs, "fixed", [result(q) for q in IDS])
    with pytest.raises(CompareError) as error:
        gather(runs, "dev", "full", ["fixed", "semantic"])
    assert "-m hybrid_rag.metrics --strategy semantic --split dev" in str(error.value)
    with pytest.raises(CompareError) as error:
        gather(runs, "dev", "retrieval", ["fixed"])
    assert "--retrieval-only" in str(error.value)


def test_a_different_model_or_setting_between_strategies_is_flagged(runs):
    save(runs, "fixed", [result(q) for q in IDS], threshold=0.38)
    save(runs, "structure", [result(q, answered_by="writer/b", judged_by="judge/b") for q in IDS], threshold=0.5)
    strategies = gather(runs, "dev", "full", ["fixed", "structure"])
    report, _ = build_report(strategies, common_ids(strategies), "dev", "full", runs)
    assert "different models answered or judged" in report
    assert "different settings" in report


def test_answers_the_judge_could_not_grade_are_counted_not_dropped_silently(runs):
    failed = result("g01")
    failed.error, failed.correctness = "the judge did not reply", None
    save(runs, "fixed", [failed, *[result(q) for q in IDS[1:]]])
    save(runs, "structure", [result(q) for q in IDS])
    strategies = gather(runs, "dev", "full", ["fixed", "structure"])
    report, _ = build_report(strategies, common_ids(strategies), "dev", "full", runs)
    assert "1 answers could not be graded" in report


def test_a_retrieval_only_comparison_uses_retrieval_metrics_only(runs):
    for strategy, found in (("fixed", 1), ("structure", 0)):
        save(runs, strategy, [QuestionResult(q, "lookup", "dev", True, False, None, 0.8, found, 1, 1 if found else None,
                                             context_chars=3000) for q in IDS], mode="retrieval")
    strategies = gather(runs, "dev", "retrieval", ["fixed", "structure"])
    report, decision = build_report(strategies, common_ids(strategies), "dev", "retrieval", runs)
    assert decision.winner == "fixed" and "correct" not in report.split("## Differences")[0].lower().replace("correct = ", "")


# --- the command ---


def command(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["compare", *arguments])
    return compare_command.main()


def test_the_report_command_needs_no_network_key_or_model(runs, tmp_path, monkeypatch, capsys):
    fill(runs, {"fixed": lambda q: 1.0, "structure": lambda q: 0.0 if q in IDS[:6] else 1.0})

    def no_network(*args, **kwargs):
        raise AssertionError("the comparison must not use the network")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    reports = tmp_path / "reports"
    code = command(monkeypatch, "--strategies", "fixed", "structure", "--runs-dir", str(runs),
                   "--data-dir", str(tmp_path / "nodata"), "--report-dir", str(reports))
    output = capsys.readouterr().out
    assert code == 0 and "# Chunking strategy comparison" in output and "**fixed** wins" in output
    assert len(list(reports.glob("chunking_comparison_dev_full_*.md"))) == 1


def test_the_command_reports_a_missing_run_without_a_traceback(runs, monkeypatch, capsys):
    save(runs, "fixed", [result(q) for q in IDS])
    assert command(monkeypatch, "--strategies", "fixed", "semantic", "--runs-dir", str(runs)) == 1
    assert "no saved full run of the 'semantic' strategy" in capsys.readouterr().err
    assert command(monkeypatch, "--strategies", "fixed", "--runs-dir", str(runs)) == 1
    assert "at least two strategies" in capsys.readouterr().err


def test_the_test_split_report_needs_the_word_test_typed_first(runs, monkeypatch, capsys):
    for strategy in ("fixed", "structure"):
        save(runs, strategy, [result(q) for q in IDS], split="test")
    args = ("--split", "test", "--strategies", "fixed", "structure", "--runs-dir", str(runs), "--no-save")
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    assert command(monkeypatch, *args) == 1 and "Not run." in capsys.readouterr().err
    monkeypatch.setattr("builtins.input", lambda prompt="": "test")
    assert command(monkeypatch, *args) == 0 and "HELD-OUT" in capsys.readouterr().err

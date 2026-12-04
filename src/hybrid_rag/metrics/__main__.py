"""Command line:  python -m hybrid_rag.metrics

Runs the golden questions through the pipeline and reports correctness, faithfulness,
citation accuracy and retrieval relevance, then compares with the previous run.
"""

import argparse
import sys
from pathlib import Path

from ..answer.refusal import check_min_confidence, min_confidence
from ..chunking import STRATEGIES
from ..chunking.pipeline import load_documents
from ..embeddings import CachedEmbedder, EmbeddingError, OpenRouterEmbedder, cache_path
from ..evaluation import SPLITS, check_positions, held_out_notice, load_questions, locate_groups, select
from ..indexing import IndexingError, load_indexes
from ..llm import ChatChain, ChatError
from ..reranking import OpenRouterReranker, RerankError
from ..retrieval import DENSE_WEIGHT, RetrievalError, check_model, check_weight
from .judge_test import load_correctness_cases, print_correctness_test, run_correctness_test
from .report import load_run, print_comparison, print_questions, print_summary, runs_like, save_run
from .suite import run_suite

QUESTIONS = Path("evaluation/golden.jsonl")
CASES = Path("evaluation/correctness_cases.jsonl")
RUNS = Path("evaluation/runs")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.metrics",
        description="Score the pipeline on the golden questions: correctness, faithfulness, "
                    "citation accuracy and retrieval relevance.",
    )
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="dev",
                        help="dev (the default, for tuning), test (held out, run once at the end) or all")
    parser.add_argument("--strategy", choices=STRATEGIES, default="structure")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="only measure retrieval relevance: no answer or judge request (a few cents of reranking)")
    parser.add_argument("--only", nargs="+", metavar="ID", help="only these question IDs")
    parser.add_argument("--dense-weight", type=float, default=DENSE_WEIGHT)
    parser.add_argument("--min-confidence", type=float, default=None, metavar="SCORE",
                        help="the refusal threshold (default: MIN_RETRIEVAL_CONFIDENCE in .env, else built in)")
    parser.add_argument("--compare", type=Path, default=None, metavar="RUN.json",
                        help="compare with this saved run (default: the latest run of the same split, mode and strategy)")
    parser.add_argument("--no-compare", action="store_true", help="do not compare with an earlier run")
    parser.add_argument("--no-save", action="store_true", help="do not save this run")
    parser.add_argument("--label", default="", help="a short word added to the saved file's name")
    parser.add_argument("--judge-test", action="store_true",
                        help="measure the correctness judge on six hand-made cases (one request)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    return parser


def _judge_test(args) -> int:
    try:
        cases = load_correctness_cases(args.cases)
        chat = ChatChain()
        rows, reply = run_correctness_test(cases, chat)
    except (ChatError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print_correctness_test(rows, reply)
    print(f"\n{chat.requests} free-model requests")
    return 0


def _confirm_test_run(args) -> bool:
    """The held-out questions are a final exam: make the person say so before using them."""
    earlier = runs_like(args.runs_dir, {"split": "test", "mode": "full" if not args.retrieval_only else "retrieval",
                                        "strategy": args.strategy}) if args.split == "test" else []
    print(held_out_notice(args.split), file=sys.stderr)
    if earlier:
        print(f"A test run of this kind was already saved on {earlier[-1].meta.get('created', 'an earlier day')}. "
              "Run it again only if the pipeline changed for a reason that does not come from these results.",
              file=sys.stderr)
    try:
        return input("Type  test  to continue: ").strip() == "test"
    except EOFError:
        return False


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.judge_test:
        return _judge_test(args)

    embedder = reranker = chat = None
    try:
        check_weight(args.dense_weight)
        if args.min_confidence is not None:
            check_min_confidence(args.min_confidence)
        questions = select(load_questions(args.questions), args.split)
        if args.only:
            unknown = set(args.only) - {q.id for q in questions}
            if unknown:
                raise ValueError(f"no such question in the {args.split} split: {', '.join(sorted(unknown))}")
            questions = [q for q in questions if q.id in args.only]
        if not questions:
            raise ValueError(f"the question file has no '{args.split}' questions")
        if args.split in ("test", "all") and not _confirm_test_run(args):
            print("Not run.", file=sys.stderr)
            return 1
        indexes = load_indexes(args.data_dir, args.strategy)
        documents = {d.source_file: d for d in load_documents(args.data_dir)}
        check_positions(indexes, documents, args.strategy)
        groups = {q.id: locate_groups(documents, q) for q in questions}
        # Find a missing key before anything costs money.
        embedder = CachedEmbedder(OpenRouterEmbedder(), cache_path(args.data_dir))
        check_model(indexes, embedder.model)
        reranker = OpenRouterReranker()
        if not args.retrieval_only:
            chat = ChatChain()
        threshold = args.min_confidence if args.min_confidence is not None else min_confidence()
        embedder([q.question for q in questions])  # one request for every question
        results, stopped = run_suite(
            questions, groups, indexes, embedder, embedder.model, reranker, chat, args.dense_weight, threshold,
            lambda number, total, name: print(f"[{number}/{total}] {name}", file=sys.stderr),
        )
    except (
        ChatError, EmbeddingError, FileNotFoundError, IndexingError, RerankError, RetrievalError, ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    full = chat is not None
    meta = {
        "split": args.split, "mode": "full" if full else "retrieval", "strategy": args.strategy,
        "dense_weight": args.dense_weight, "threshold": threshold, "complete": stopped is None,
        "stopped": stopped, "questions_planned": [q.id for q in questions],
        "embedding_model": embedder.model, "reranker": reranker.model,
        "answer_models": sorted({r.answer_model for r in results if r.answer_model}),
        "judge_models": sorted({r.judge_model for r in results if r.judge_model}),
        "free_requests": chat.requests if chat else 0,
    }
    print(f"questions: {len(results)} of {len(questions)} ({args.split} split), "
          f"{'full pipeline' if full else 'retrieval only'}, chunking '{args.strategy}'")
    if held_out_notice(args.split):
        print(held_out_notice(args.split))
    print()
    print_questions(results, full)
    print_summary(results, full)
    print(f"refusal threshold: {threshold:.2f}")
    if full:
        print(f"answered by: {', '.join(meta['answer_models']) or 'nobody'}; judged by: {', '.join(meta['judge_models']) or 'nobody'}")
    if stopped:
        print(f"\nSTOPPED after {len(results)} of {len(questions)} questions: {stopped}")

    if not args.no_compare and results:
        previous = None
        try:
            if args.compare:
                previous = load_run(args.compare)
            else:
                earlier = runs_like(args.runs_dir, meta)
                previous = earlier[-1] if earlier else None
        except (OSError, ValueError, KeyError) as error:
            print(f"\ncould not read the run to compare with: {error}", file=sys.stderr)
        if previous:
            print_comparison(results, previous)
        else:
            print("\nNo earlier run of the same split, mode and strategy to compare with.")
    if not args.no_save and results:
        print(f"\nsaved: {save_run(args.runs_dir, meta, results, args.label)}")
    print(f"embedded {embedder.sent} questions ({embedder.reused} from the saved copy); "
          f"reranked in {reranker.calls} calls, ${reranker.cost:.6f}; "
          f"{chat.requests if chat else 0} free-model requests")
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())

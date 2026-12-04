"""Command line:  python -m hybrid_rag.answer "your question" """

import argparse
import sys
from pathlib import Path

from ..chunking import STRATEGIES
from ..chunking.pipeline import load_documents
from ..embeddings import CachedEmbedder, EmbeddingError, OpenRouterEmbedder, cache_path
from ..evaluation import SPLITS, check_positions, held_out_notice, load_questions, locate, select
from ..indexing import IndexingError, load_indexes
from ..llm import ChatChain, ChatError, free_text_models
from ..openrouter import make_clients
from ..reranking import OpenRouterReranker, RerankError
from ..retrieval import DENSE_WEIGHT, RetrievalError, check_model, check_request, check_weight
from .check import check_answer, print_check
from .confidence import compute_confidence, format_confidence
from .judge_test import (
    load_cases,
    load_pairs,
    print_completeness_test,
    print_judge_test,
    run_completeness_test,
    run_judge_test,
)
from .pipeline import answer_question
from .prompt import source_line
from .refusal import check_min_confidence, format_refusal, min_confidence
from .verify import format_verification, verify_answer

QUESTIONS = Path("evaluation/golden.jsonl")
JUDGE_PAIRS = Path("evaluation/judge_pairs.jsonl")
COMPLETENESS_CASES = Path("evaluation/completeness_cases.jsonl")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.answer",
        description="Answer a question from the documents, with numbered sources.",
    )
    parser.add_argument("question", nargs="?", help="the question to answer")
    parser.add_argument("--strategy", choices=STRATEGIES, default="structure")
    parser.add_argument(
        "--dense-weight", type=float, default=DENSE_WEIGHT,
        help="from 0 to 1, keyword search gets the rest (default 0.7)",
    )
    parser.add_argument(
        "--min-confidence", type=float, default=None, metavar="SCORE",
        help="no answer is written when the best chunk's relevance score is below this "
             "(default: MIN_RETRIEVAL_CONFIDENCE in .env, else the built-in value)",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="try the starter questions (one free-model request each)",
    )
    parser.add_argument("--only", nargs="+", metavar="ID", help="with --check: only these question IDs")
    parser.add_argument(
        "--split", choices=(*SPLITS, "all"), default="dev",
        help="with --check: dev (the default, for tuning), test (held out, run once at the end) or all",
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="ask a judge model whether each cited source supports its claim (one more request per answer)",
    )
    parser.add_argument(
        "--confidence", action="store_true",
        help="also give a confidence score from retrieval, citation coverage and completeness "
             "(includes --verify)",
    )
    parser.add_argument(
        "--judge-test", action="store_true",
        help="measure the judge on hand-made pairs and completeness cases (two requests)",
    )
    parser.add_argument(
        "--free-models", action="store_true", help="list the free text models OpenRouter offers now"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--judge-pairs", type=Path, default=JUDGE_PAIRS)
    parser.add_argument("--completeness-cases", type=Path, default=COMPLETENESS_CASES)
    return parser


def _judge_test(args) -> int:
    try:
        pairs = load_pairs(args.judge_pairs)
        cases = load_cases(args.completeness_cases)
        chat = ChatChain()
        rows, reply = run_judge_test(pairs, chat)
        print_judge_test(rows, reply)
        print()
        case_rows, case_reply = run_completeness_test(cases, chat)
    except (ChatError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print_completeness_test(case_rows, case_reply)
    print(f"\n{chat.requests} free-model requests")
    return 0


def _list_free_models() -> int:
    clients = make_clients()
    if not clients:
        print("error: OPENROUTER_API_KEY is not set. Add it to the .env file.", file=sys.stderr)
        return 1
    chain = ChatChain(clients).models
    for model, context in free_text_models(clients[0]):
        print(f"{model:<52}{context:>10} tokens{'   <- in your chain' if model in chain else ''}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.free_models:
        return _list_free_models()
    if args.judge_test:
        return _judge_test(args)
    if not args.check and not args.question:
        parser.error("give a question, or use --check, --judge-test or --free-models")

    embedder = reranker = chat = None
    stopped = None  # a chat failure partway through --check: the finished rows are still shown
    try:
        check_weight(args.dense_weight)
        if args.min_confidence is not None:
            check_min_confidence(args.min_confidence)
        if args.question:
            check_request(args.question, 1)
        indexes = load_indexes(args.data_dir, args.strategy)
        rows = []
        questions = []
        if args.check:
            questions = select(load_questions(args.questions), args.split)
            if args.only:
                unknown = set(args.only) - {q.id for q in questions}
                if unknown:
                    raise ValueError(
                        f"no such question in the {args.split} split: {', '.join(sorted(unknown))}"
                    )
                questions = [q for q in questions if q.id in args.only]
            if not questions:
                raise ValueError(f"the question file has no '{args.split}' questions")
            documents = {d.source_file: d for d in load_documents(args.data_dir)}
            check_positions(indexes, documents, args.strategy)
            spans = {q.id: locate(documents, q) for q in questions}
        # Find a missing key before anything costs money.
        embedder = CachedEmbedder(OpenRouterEmbedder(), cache_path(args.data_dir))
        check_model(indexes, embedder.model)
        reranker = OpenRouterReranker()
        chat = ChatChain()
        threshold = args.min_confidence if args.min_confidence is not None else min_confidence()
        if args.check:
            # One embedding request for every question, so each answer finds its question saved
            # (free embedding requests are limited per day, and each request counts).
            embedder([q.question for q in questions])

        def ask(text: str):
            return answer_question(
                text, indexes, embedder, embedder.model, reranker, chat, args.dense_weight, threshold
            )

        def judge(answer):
            if not (args.verify or args.confidence):
                return None
            return verify_answer(answer, chat, completeness=args.confidence)

        if args.check:
            for number, question in enumerate(questions, 1):
                print(f"[{number}/{len(questions)}] {question.id}", file=sys.stderr)
                try:
                    answer = ask(question.question)
                    if answer.refusal and answer.refusal.reason == "unavailable":
                        stopped = answer.refusal.detail  # every question after this would fail the same way
                        break
                    verification = judge(answer)
                    confidence = compute_confidence(answer, verification) if args.confidence else None
                    rows.append(check_answer(question, spans[question.id], answer, verification, confidence))
                except ChatError as error:
                    if not rows:
                        raise
                    stopped = error
                    break
        else:
            answer = ask(args.question)
            verification = judge(answer)
            confidence = compute_confidence(answer, verification) if args.confidence else None
    except (
        ChatError, EmbeddingError, FileNotFoundError, IndexingError, RerankError, RetrievalError,
        ValueError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.check:
        print(f"questions: {len(questions)} ({args.split} split)")
        if held_out_notice(args.split):
            print(held_out_notice(args.split))
        print()
        print_check(rows)
        print(f"minimum retrieval confidence for an answer: {threshold:.2f}")
        if stopped:
            print(f"\nSTOPPED after {len(rows)} of {len(questions)} questions: {stopped}")
    else:
        _print_answer(answer)
        if verification:
            print(f"\n{format_verification(verification)}")
        if confidence:
            print(f"\n{format_confidence(confidence)}")
    print(
        f"\nembedded {embedder.sent} questions ({embedder.reused} from the saved copy); "
        f"reranked in {reranker.calls} calls, ${reranker.cost:.6f}; "
        f"{chat.requests} free-model requests"
    )
    return 1 if stopped else 0


def _print_answer(answer) -> None:
    print(f"Question: {answer.question}\n")
    if answer.refusal:
        print(format_refusal(answer.refusal))
        if answer.reply:
            for skipped in answer.reply.skipped:
                print(f"\n  skipped first: {skipped}")
        return
    print(f"Answer (written by {answer.reply.model}, key {answer.reply.key_number}):")
    print(answer.text)
    print("\nSources:")
    for number, source in enumerate(answer.sources, 1):
        cited = "  <- cited" if number in answer.cited else ""
        print(f"  [{number}] {source_line(source.chunk)}  (relevance {source.score:.3f}){cited}")
    notes = []
    if answer.declined:
        notes.append("the model said the documents do not hold the answer")
    if answer.uncited:
        notes.append("the answer cites no source, so it cannot be checked")
    if answer.invalid:
        notes.append(f"it cites numbers that match no source: {answer.invalid}")
    for skipped in answer.reply.skipped:
        notes.append(f"skipped first: {skipped}")
    if notes:
        print("\nNotes:")
        print("\n".join(f"  - {note}" for note in notes))


if __name__ == "__main__":
    sys.exit(main())

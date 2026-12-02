"""Command line:  python -m hybrid_rag.indexing --strategy fixed structure semantic"""

import argparse
import sys
from pathlib import Path

from ..chunking import STRATEGIES
from ..embeddings import CachedEmbedder, EmbeddingError, OpenRouterEmbedder, cache_path
from .dedup import THRESHOLD, Finding, check_threshold
from .pipeline import (
    IndexingError,
    build_index,
    check_index,
    load_indexes,
    load_report,
    read_chunks,
)


def _describe(finding: Finding) -> str:
    action = "skipped" if finding.skipped else "kept"
    return (
        f"  {action:<8}{finding.similarity:.3f}  {finding.reason:<16}"
        f"{finding.source_file} #{finding.chunk_index}  matches  "
        f"{finding.match_file} #{finding.match_index}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.indexing",
        description="Embed chunks and build the vector and keyword indexes.",
    )
    parser.add_argument("--strategy", nargs="+", required=True, choices=STRATEGIES)
    parser.add_argument(
        "--threshold", type=float, default=THRESHOLD,
        help="skip chunks whose cosine similarity to a kept chunk is above this (default 0.95)",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="only compare the stored indexes with the chunk files (no API calls)",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    embedder = None
    in_sync = True
    reports: dict[str, list[Finding]] = {}
    try:
        check_threshold(args.threshold)
        for strategy in args.strategy:  # find missing chunk files before spending money
            read_chunks(args.data_dir, strategy)
        if not args.check:
            embedder = CachedEmbedder(OpenRouterEmbedder(), cache_path(args.data_dir))
        print(
            f"{'strategy':<11}{'chunk file':>11}{'skipped':>9}{'vectors':>9}{'BM25':>6}"
            f"{'close calls':>13}  in sync"
        )
        for strategy in args.strategy:
            if embedder:
                build_index(args.data_dir, strategy, embedder, embedder.model, args.threshold)
            problems = check_index(args.data_dir, strategy)
            indexes = load_indexes(args.data_dir, strategy)
            reports[strategy] = report = load_report(args.data_dir, strategy)
            skipped = sum(finding.skipped for finding in report)
            in_sync = in_sync and not problems
            print(
                f"{strategy:<11}{len(read_chunks(args.data_dir, strategy)):>11}{skipped:>9}"
                f"{indexes.collection.count():>9}{indexes.bm25.corpus_size:>6}"
                f"{len(report) - skipped:>13}  {'; '.join(problems) or 'yes'}"
            )
    except (EmbeddingError, IndexingError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    for strategy, report in reports.items():
        if report:
            print(f"\n{strategy}:")
            print("\n".join(_describe(finding) for finding in report))

    if embedder:
        print(f"\nembeddings: {embedder.model}, {embedder.sent} chunks sent, {embedder.reused} from the saved copy")
        print(f"saved to {args.data_dir / 'index'}")
    return 0 if in_sync else 1


if __name__ == "__main__":
    sys.exit(main())

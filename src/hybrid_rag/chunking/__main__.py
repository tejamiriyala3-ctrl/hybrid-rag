"""Command line:  python -m hybrid_rag.chunking --strategy fixed structure semantic"""

import argparse
import sys
from pathlib import Path
from statistics import median

from ..embeddings import CachedEmbedder, EmbeddingError, OpenRouterEmbedder, cache_path
from .pipeline import (
    STRATEGIES,
    ChunkingConfig,
    build_chunks,
    count_split_code_blocks,
    load_documents,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.chunking", description="Cut loaded documents into chunks."
    )
    parser.add_argument("--strategy", nargs="+", required=True, choices=STRATEGIES)
    parser.add_argument("--size", type=int, default=ChunkingConfig.size)
    parser.add_argument("--overlap", type=int, default=ChunkingConfig.overlap)
    parser.add_argument("--percentile", type=float, default=ChunkingConfig.percentile)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    try:
        configs = [
            ChunkingConfig(name, args.size, args.overlap, args.percentile)
            for name in args.strategy
        ]
        # Check for the API key before doing any work.
        embedder = (
            CachedEmbedder(OpenRouterEmbedder(), cache_path(args.data_dir))
            if "semantic" in args.strategy else None
        )
        documents = load_documents(args.data_dir)
        print(f"{'strategy':<11}{'chunks':>7}{'min':>6}{'median':>8}{'max':>6}  code blocks split")
        for config in configs:
            chunks = build_chunks(args.data_dir, config, embedder)
            sizes = [c.char_count for c in chunks]
            split, total = count_split_code_blocks(documents, chunks)
            print(
                f"{config.strategy:<11}{len(chunks):>7}{min(sizes):>6}"
                f"{round(median(sizes)):>8}{max(sizes):>6}  {split} of {total}"
            )
    except (EmbeddingError, FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if embedder:
        print(f"\nembeddings: {embedder.model}, {embedder.sent} texts sent, {embedder.reused} from the saved copy")
    print(f"saved to {args.data_dir / 'chunks'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

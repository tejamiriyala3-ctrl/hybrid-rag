"""Command line:  python -m hybrid_rag.retrieval "How do I set a timeout?" """

import argparse
import sys
from pathlib import Path

from ..chunking import STRATEGIES
from ..embeddings import EmbeddingError, OpenRouterEmbedder
from ..indexing import IndexingError, load_indexes
from .dense import check_model, search_vector
from .results import DEFAULT_K, Result, RetrievalError, check_request
from .sparse import keyword_search, matched_words

DEFAULT_STRATEGY = "structure"
DEFAULT_SEARCH = "dense"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.retrieval",
        description="Show the chunks that best match a question.",
    )
    parser.add_argument("question")
    parser.add_argument(
        "--search", choices=("dense", "keyword", "both"), default=DEFAULT_SEARCH,
        help="by meaning (dense, the default), by words (keyword, free) or both",
    )
    parser.add_argument(
        "--strategy", choices=(*STRATEGIES, "all"), default=DEFAULT_STRATEGY,
        help="which chunks to search (default: structure)",
    )
    parser.add_argument("-k", type=int, default=DEFAULT_K, help="number of results (default 10)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    return parser


def _show(result: Result) -> str:
    chunk = result.chunk
    place = f"{chunk['source_file']} #{chunk['chunk_index']}"
    if chunk["page_number"]:
        place += f", page {chunk['page_number']}"
    if chunk["heading_path"]:
        place += f"  [{chunk['heading_path']}]"
    excerpt = " ".join(chunk["text"].split())
    if len(excerpt) > 110:
        excerpt = excerpt[:107] + "..."
    return f"{result.rank:>3}  {result.score:.3f}  {place}\n            {excerpt}"


def main() -> int:
    args = build_parser().parse_args()
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    dense = args.search in ("dense", "both")
    keyword = args.search in ("keyword", "both")
    embedder = None
    try:
        question = check_request(args.question, args.k)
        # Open and check every index before paying for the question's embedding.
        indexes = {name: load_indexes(args.data_dir, name) for name in strategies}
        if dense:  # keyword search needs no API key at all
            embedder = OpenRouterEmbedder()
            for index in indexes.values():
                check_model(index, embedder.model)
            (vector,) = embedder([question])
        for name, index in indexes.items():
            if dense:
                print(f"\n{name} chunks, dense search (similarity, high to low):")
                for result in search_vector(index, vector, args.k):
                    print(_show(result))
            if keyword:
                print(f"\n{name} chunks, keyword search (BM25 score, high to low):")
                results = keyword_search(index, question, args.k)
                if not results:
                    print("     no chunk shares a word with the question (common words are ignored)")
                for result in results:
                    print(_show(result))
                    print(f"            matched: {', '.join(matched_words(question, result.chunk))}")
    except (EmbeddingError, IndexingError, RetrievalError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if embedder:
        print(f"\nembedded the question: {embedder.tokens} tokens, ${embedder.cost:.8f}")
    else:
        print("\nkeyword search only: no API call, no cost")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command line:  python -m hybrid_rag.retrieval "How do I set a timeout?" """

import argparse
import sys
from pathlib import Path

from ..chunking import STRATEGIES
from ..embeddings import EmbeddingError, OpenRouterEmbedder
from ..indexing import IndexingError, load_indexes
from .dense import check_model, search_vector
from .fusion import DENSE_WEIGHT, check_weight, search_hybrid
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
        "--search", choices=("dense", "keyword", "both", "hybrid"), default=DEFAULT_SEARCH,
        help="by meaning (dense, the default), by words (keyword, free), both lists, "
        "or hybrid (the two merged into one list)",
    )
    parser.add_argument(
        "--dense-weight", type=float,
        help="hybrid only: from 0 to 1, keyword search gets the rest (default 0.7)",
    )
    parser.add_argument(
        "--strategy", choices=(*STRATEGIES, "all"), default=DEFAULT_STRATEGY,
        help="which chunks to search (default: structure)",
    )
    parser.add_argument("-k", type=int, default=DEFAULT_K, help="number of results (default 10)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    return parser


def _show(result: Result, digits: int = 3) -> str:
    chunk = result.chunk
    place = f"{chunk['source_file']} #{chunk['chunk_index']}"
    if chunk["page_number"]:
        place += f", page {chunk['page_number']}"
    if chunk["heading_path"]:
        place += f"  [{chunk['heading_path']}]"
    excerpt = " ".join(chunk["text"].split())
    if len(excerpt) > 110:
        excerpt = excerpt[:107] + "..."
    return f"{result.rank:>3}  {result.score:.{digits}f}  {place}\n            {excerpt}"


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.dense_weight is not None and args.search != "hybrid":
        parser.error("--dense-weight only applies to --search hybrid")
    weight = DENSE_WEIGHT if args.dense_weight is None else args.dense_weight
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    dense = args.search in ("dense", "both")
    keyword = args.search in ("keyword", "both")
    hybrid = args.search == "hybrid"
    embedder = vector = None
    try:
        question = check_request(args.question, args.k)
        check_weight(weight)
        # Open and check every index before paying for the question's embedding.
        indexes = {name: load_indexes(args.data_dir, name) for name in strategies}
        # Keyword search, and hybrid search with dense weight 0, need no API key.
        if dense or (hybrid and weight > 0):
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
            if hybrid:
                print(f"\n{name} chunks, hybrid search (dense weight {weight:g}, "
                      f"keyword weight {1 - weight:g}):")
                results = search_hybrid(index, question, vector, weight, args.k)
                if not results:
                    print("     nothing was found")
                for result in results:
                    dense_rank = result.dense_rank or ("-" if weight > 0 else "not run")
                    print(_show(result, digits=4))
                    print(f"            dense rank: {dense_rank} | "
                          f"keyword rank: {result.keyword_rank or '-'}")
    except (EmbeddingError, IndexingError, RetrievalError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if embedder:
        print(f"\nembedded the question: {embedder.tokens} tokens, ${embedder.cost:.8f}")
    else:
        print("\nno API call, no cost")
    return 0


if __name__ == "__main__":
    sys.exit(main())

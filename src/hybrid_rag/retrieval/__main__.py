"""Command line:  python -m hybrid_rag.retrieval "How do I set a timeout?" """

import argparse
import sys
from pathlib import Path

from ..chunking import STRATEGIES
from ..embeddings import CachedEmbedder, EmbeddingError, OpenRouterEmbedder, cache_path
from ..indexing import Indexes, IndexingError, load_indexes
from ..reranking import OpenRouterReranker, RerankError
from .dense import check_model, search_vector
from .fusion import CANDIDATES, DENSE_WEIGHT, check_weight, search_hybrid
from .rerank import TOP_N, rerank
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
        "--rerank", action="store_true",
        help=f"reorder {CANDIDATES} candidates by relevance (uses the API, costs a little)",
    )
    parser.add_argument(
        "--strategy", choices=(*STRATEGIES, "all"), default=DEFAULT_STRATEGY,
        help="which chunks to search (default: structure)",
    )
    parser.add_argument(
        "-k", type=int,
        help=f"number of results shown (default {DEFAULT_K}, or {TOP_N} with --rerank)",
    )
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


def _candidates(
    search: str, index: Indexes, question: str, vector: list[float] | None, weight: float
) -> list[Result]:
    """What one search hands to the reranker."""
    if search == "dense":
        return search_vector(index, vector, CANDIDATES)
    if search == "keyword":
        return keyword_search(index, question, CANDIDATES)
    return search_hybrid(index, question, vector, weight, CANDIDATES)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.dense_weight is not None and args.search != "hybrid":
        parser.error("--dense-weight only applies to --search hybrid")
    if args.rerank and args.search == "both":
        parser.error("--rerank needs a single list: dense, keyword or hybrid")
    weight = DENSE_WEIGHT if args.dense_weight is None else args.dense_weight
    k = args.k if args.k is not None else (TOP_N if args.rerank else DEFAULT_K)
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    dense = args.search in ("dense", "both")
    keyword = args.search in ("keyword", "both")
    hybrid = args.search == "hybrid"
    embedder = reranker = vector = None
    try:
        question = check_request(args.question, k)
        check_weight(weight)
        # Open and check every index before paying for anything.
        indexes = {name: load_indexes(args.data_dir, name) for name in strategies}
        if args.rerank:
            reranker = OpenRouterReranker()
        # Keyword search, and hybrid search with dense weight 0, need no embedding.
        if dense or (hybrid and weight > 0):
            embedder = CachedEmbedder(OpenRouterEmbedder(), cache_path(args.data_dir))
            for index in indexes.values():
                check_model(index, embedder.model)
            (vector,) = embedder([question])
        for name, index in indexes.items():
            weights = f" (dense weight {weight:g}, keyword weight {1 - weight:g})" if hybrid else ""
            if reranker:
                candidates = _candidates(args.search, index, question, vector, weight)
                results = rerank(question, candidates, reranker)
                print(f"\n{name} chunks, {args.search} search{weights}, then reranked "
                      f"{len(candidates)} candidates (relevance, high to low):")
                if not results:
                    print("     nothing to rerank: the search found no chunk")
                for result in results[:k]:
                    print(_show(result, digits=4))
                    print(f"            before reranking: #{result.before_rank}, "
                          f"now #{result.rank}")
                continue
            if dense:
                print(f"\n{name} chunks, dense search (similarity, high to low):")
                for result in search_vector(index, vector, k):
                    print(_show(result))
            if keyword:
                print(f"\n{name} chunks, keyword search (BM25 score, high to low):")
                results = keyword_search(index, question, k)
                if not results:
                    print("     no chunk shares a word with the question (common words are ignored)")
                for result in results:
                    print(_show(result))
                    print(f"            matched: {', '.join(matched_words(question, result.chunk))}")
            if hybrid:
                print(f"\n{name} chunks, hybrid search{weights}:")
                results = search_hybrid(index, question, vector, weight, k)
                if not results:
                    print("     nothing was found")
                for result in results:
                    dense_rank = result.dense_rank or ("-" if weight > 0 else "not run")
                    print(_show(result, digits=4))
                    print(f"            dense rank: {dense_rank} | "
                          f"keyword rank: {result.keyword_rank or '-'}")
    except (EmbeddingError, IndexingError, RerankError, RetrievalError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print()
    if embedder:
        print(f"embedded the question with {embedder.model} ({embedder.sent} sent, {embedder.reused} from the saved copy)")
    if reranker and reranker.calls:
        print(f"reranked: {reranker.tokens} tokens, ${reranker.cost:.8f}")
    if not embedder and not (reranker and reranker.calls):
        print("no API call, no cost")
    return 0


if __name__ == "__main__":
    sys.exit(main())

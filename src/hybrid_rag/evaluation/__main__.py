"""Command line:  python -m hybrid_rag.evaluation"""

import argparse
import sys
from pathlib import Path

from ..chunking import STRATEGIES
from ..chunking.pipeline import load_documents
from ..embeddings import EmbeddingError, OpenRouterEmbedder
from ..indexing import Indexes, IndexingError, load_indexes
from ..reranking import OpenRouterReranker, RerankError
from ..retrieval import (
    CANDIDATES,
    DENSE_WEIGHT,
    RetrievalError,
    check_model,
    check_weight,
    exact_ids,
    fuse,
    keyword_search,
    search_vector,
)
from .questions import first_hit_rank, load_questions, locate, summarise
from .rerank_report import print_rerank_report

QUESTIONS = Path("evaluation/starter_questions.jsonl")
SEARCHES = ("dense", "keyword", "hybrid")
SCORE_DIGITS = {"dense": 3, "keyword": 1, "hybrid": 4}  # each search has its own scale
LABEL = 36  # width of the question column
CELL = 8  # width of one result column


def _check_positions(indexes: Indexes, documents: dict, strategy: str) -> None:
    """Hits are judged by position, so the index must match the loaded documents."""
    for chunk in indexes.chunks:
        document = documents.get(chunk["source_file"])
        if not document or document.text[chunk["start_char"] : chunk["end_char"]] != chunk["text"]:
            raise IndexingError(
                f"the '{strategy}' index is out of date. Run chunking and indexing again."
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.evaluation",
        description="Report how highly each search ranks the known answers.",
    )
    parser.add_argument("--strategy", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument(
        "--search", choices=(*SEARCHES, "all"), default="all",
        help="which search to measure (default all; keyword alone is free)",
    )
    parser.add_argument(
        "--dense-weight", type=float, default=DENSE_WEIGHT,
        help="hybrid search: from 0 to 1, keyword search gets the rest (default 0.7)",
    )
    parser.add_argument(
        "--rerank", action="store_true",
        help="also show what reranking changes (uses the API, costs about a cent)",
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    searches = SEARCHES if args.search == "all" else (args.search,)
    weight = args.dense_weight
    # The reranking comparison needs both kinds of results.
    use_dense = args.rerank or "dense" in searches or ("hybrid" in searches and weight > 0)
    use_keyword = args.rerank or "keyword" in searches or "hybrid" in searches
    embedder = reranker = None

    try:
        check_weight(weight)
        questions = load_questions(args.questions)
        documents = {d.source_file: d for d in load_documents(args.data_dir)}
        spans = {q.id: locate(documents, q) for q in questions}
        indexes = {name: load_indexes(args.data_dir, name) for name in args.strategy}
        for name, index in indexes.items():
            _check_positions(index, documents, name)
        if args.rerank:
            reranker = OpenRouterReranker()  # find a missing key before paying for anything
        if use_dense:
            embedder = OpenRouterEmbedder()
            for index in indexes.values():
                check_model(index, embedder.model)
            # One embedding per question, shared by all strategies.
            vectors = dict(zip((q.id for q in questions), embedder([q.question for q in questions])))
    except (
        EmbeddingError, FileNotFoundError, IndexingError, RerankError, RetrievalError, ValueError
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    answerable = [q for q in questions if q.expected]
    columns = [(name, search) for name in indexes for search in searches]
    ranks: dict[tuple[str, str], list[int | None]] = {column: [] for column in columns}
    either = {name: 0 for name in indexes}
    searched = {}  # (question, strategy) -> dense and keyword results, for reranking
    exact = checked = 0
    if "hybrid" in searches:
        print(f"hybrid weights: dense {weight:g}, keyword {1 - weight:g}\n")
    print(f"Rank of the first chunk holding the answer ('-' means not in the top {CANDIDATES})\n")
    print(" " * LABEL + "".join(f"{name:>{CELL * len(searches)}}" for name in indexes))
    print(f"{'question':<{LABEL}}" + "".join(f"{search:>{CELL}}" for _, search in columns))
    for question in questions:
        row = []
        for name, index in indexes.items():
            dense, keyword = [], []
            if use_dense:
                vector = vectors[question.id]
                dense = search_vector(index, vector, CANDIDATES)
                checked += 1
                exact += {r.chunk_id for r in dense} == exact_ids(index, vector, CANDIDATES)
            if use_keyword:
                keyword = keyword_search(index, question.question, CANDIDATES)
            searched[question.id, name] = dense, keyword
            lists = {"dense": dense, "keyword": keyword}
            if "hybrid" in searches:
                lists["hybrid"] = fuse(dense, keyword, weight)
            found = {
                search: first_hit_rank(lists[search], spans[question.id]) for search in searches
            }
            for search in searches:
                if question.expected:
                    ranks[name, search].append(found[search])
                    row.append(str(found[search] or "-"))
                else:  # nothing to find, so show how strong the best chunk looks
                    results = lists[search]
                    row.append(f"{results[0].score:.{SCORE_DIGITS[search]}f}" if results else "-")
            if question.expected:
                either[name] += found.get("dense") is not None or found.get("keyword") is not None
        label = f"{question.id} {question.question}"
        if len(label) > LABEL - 2:
            label = label[: LABEL - 5] + "..."
        if not question.expected:
            print("\nno answer in the documents (best score shown):")
        print(f"{label:<{LABEL}}" + "".join(f"{value:>{CELL}}" for value in row))

    total = len(answerable)
    print(f"\n{'strategy':<11}{'search':<9}{'top 1':>7}{'top 5':>7}{'top 10':>8}{'MRR':>8}"
          f"{f'top {CANDIDATES}':>9}")
    for (name, search), found_ranks in ranks.items():
        summary = summarise(found_ranks)
        top1, top5, top10, top20 = (
            f"{summary[f'top {k}']}/{total}" for k in (1, 5, 10, CANDIDATES)
        )
        print(f"{name:<11}{search:<9}{top1:>7}{top5:>7}{top10:>8}{summary['MRR']:>8.3f}{top20:>9}")
    print("MRR uses the top 10.")

    if "dense" in searches and "keyword" in searches:
        print(f"\nAnswer in the top {CANDIDATES} of dense or keyword search "
              "(the most any merge of them could hold):")
        for name in indexes:
            print(f"  {name:<11}{either[name]}/{total}")
    if reranker:
        try:
            print_rerank_report(questions, spans, searched, list(indexes), reranker)
        except (RerankError, RetrievalError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"reranking: {reranker.model}, {reranker.calls} calls, {reranker.tokens} tokens, "
              f"${reranker.cost:.6f}")
    if embedder:
        print(f"\nChromaDB returned the same chunks as an exact search in {exact} of {checked} searches.")
        print(f"embeddings: {embedder.model}, {embedder.tokens} tokens, ${embedder.cost:.8f}")
    else:
        print("\nno API call, no cost")
    return 0 if exact == checked else 1


if __name__ == "__main__":
    sys.exit(main())

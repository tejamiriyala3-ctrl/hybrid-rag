"""Command line:  python -m hybrid_rag.evaluation"""

import argparse
import sys
from pathlib import Path

from ..chunking import STRATEGIES
from ..chunking.pipeline import load_documents
from ..embeddings import EmbeddingError, OpenRouterEmbedder
from ..indexing import Indexes, IndexingError, load_indexes
from ..retrieval import (
    DEFAULT_K,
    RetrievalError,
    check_model,
    exact_ids,
    keyword_search,
    search_vector,
)
from .questions import first_hit_rank, load_questions, locate, summarise

QUESTIONS = Path("evaluation/starter_questions.jsonl")
LABEL = 44  # width of the question column
CELL = 9  # width of one result column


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
        "--search", choices=("dense", "keyword", "both"), default="both",
        help="which search to measure (default both; keyword alone is free)",
    )
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    searches = ["dense", "keyword"] if args.search == "both" else [args.search]
    embedder = None

    try:
        questions = load_questions(args.questions)
        documents = {d.source_file: d for d in load_documents(args.data_dir)}
        spans = {q.id: locate(documents, q) for q in questions}
        indexes = {name: load_indexes(args.data_dir, name) for name in args.strategy}
        for name, index in indexes.items():
            _check_positions(index, documents, name)
        if "dense" in searches:
            embedder = OpenRouterEmbedder()
            for index in indexes.values():
                check_model(index, embedder.model)
            # One embedding per question, shared by all strategies.
            vectors = dict(zip((q.id for q in questions), embedder([q.question for q in questions])))
    except (EmbeddingError, FileNotFoundError, IndexingError, RetrievalError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    answerable = [q for q in questions if q.expected]
    columns = [(name, search) for name in indexes for search in searches]
    ranks: dict[tuple[str, str], list[int | None]] = {column: [] for column in columns}
    exact = checked = 0
    print("Rank of the first chunk holding the answer ('-' means not in the top 10)\n")
    print(" " * LABEL + "".join(f"{name:>{CELL * len(searches)}}" for name in indexes))
    print(f"{'question':<{LABEL}}" + "".join(f"{search:>{CELL}}" for _, search in columns))
    for question in questions:
        row = []
        for name, search in columns:
            index = indexes[name]
            if search == "dense":
                vector = vectors[question.id]
                results = search_vector(index, vector, DEFAULT_K)
                checked += 1
                exact += {r.chunk_id for r in results} == exact_ids(index, vector, DEFAULT_K)
            else:
                results = keyword_search(index, question.question, DEFAULT_K)
            if question.expected:
                rank = first_hit_rank(results, spans[question.id])
                ranks[name, search].append(rank)
                row.append(str(rank or "-"))
            else:  # nothing to find, so show how strong the best chunk looks
                digits = 3 if search == "dense" else 1
                row.append(f"{results[0].score:.{digits}f}" if results else "-")
        label = f"{question.id} {question.question}"
        if len(label) > LABEL - 2:
            label = label[: LABEL - 5] + "..."
        if not question.expected:
            print("\nno answer in the documents (best score shown):")
        print(f"{label:<{LABEL}}" + "".join(f"{value:>{CELL}}" for value in row))

    total = len(answerable)
    print(f"\n{'strategy':<11}{'search':<9}{'top 1':>7}{'top 5':>7}{'top 10':>8}{'MRR':>8}")
    for (name, search), found in ranks.items():
        summary = summarise(found)
        top1, top5, top10 = (f"{summary[k]}/{total}" for k in ("top 1", "top 5", "top 10"))
        print(f"{name:<11}{search:<9}{top1:>7}{top5:>7}{top10:>8}{summary['MRR']:>8.3f}")

    if len(searches) == 2:
        print("\nFound in the top 10 by either search (an upper limit for combining them,")
        print("not the result of a combined search):")
        for name in indexes:
            either = sum(
                a is not None or b is not None
                for a, b in zip(ranks[name, "dense"], ranks[name, "keyword"])
            )
            print(f"  {name:<11}{either}/{total}")
    if embedder:
        print(f"\nChromaDB returned the same chunks as an exact search in {exact} of {checked} searches.")
        print(f"embeddings: {embedder.model}, {embedder.tokens} tokens, ${embedder.cost:.8f}")
    else:
        print("\nkeyword search only: no API call, no cost")
    return 0 if exact == checked else 1


if __name__ == "__main__":
    sys.exit(main())

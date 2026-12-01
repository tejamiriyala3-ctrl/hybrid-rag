"""The part of the test report that shows what reranking changes."""

import time
from statistics import median

from ..reranking import Reranker
from ..retrieval import CANDIDATES, TOP_N, Result, fuse, order_by_score, score_chunks
from .questions import AnswerSpan, Question, first_hit_rank, summarise

# What the reranker is given: dense search alone, or hybrid search with this dense weight.
INPUTS = {"dense": None, "hyb 0.7": 0.7, "hyb 0.5": 0.5}
LABEL = 36  # width of the question column
CELL = 8


def print_rerank_report(
    questions: list[Question],
    spans: dict[str, list[AnswerSpan]],
    searched: dict[tuple[str, str], tuple[list[Result], list[Result]]],
    strategies: list[str],
    reranker: Reranker,
) -> None:
    """`searched` holds the dense and keyword results of each (question, strategy)."""
    columns = [(name, source) for name in strategies for source in INPUTS]
    before: dict[tuple[str, str], list[int | None]] = {column: [] for column in columns}
    after: dict[tuple[str, str], list[int | None]] = {column: [] for column in columns}
    answered_scores: dict[tuple[str, str], list[float]] = {column: [] for column in columns}
    unanswered_scores: dict[tuple[str, str], list[float]] = {column: [] for column in columns}
    seconds: list[float] = []

    print(f"\n\nReranking the {CANDIDATES} candidates. {TOP_N} would go on to the answer.")
    print("Each cell: rank of the answer before > after reranking ('-' = not a candidate)\n")
    print(" " * LABEL + "".join(f"{name:>{CELL * len(INPUTS)}}" for name in strategies))
    print(f"{'question':<{LABEL}}" + "".join(f"{source:>{CELL}}" for _, source in columns))
    for question in questions:
        row = []
        for name in strategies:
            dense, keyword = searched[question.id, name]
            candidates = {
                source: dense if weight is None else fuse(dense, keyword, weight)
                for source, weight in INPUTS.items()
            }
            # One call scores every chunk of the three lists, each chunk only once.
            chunks = [r.chunk for results in candidates.values() for r in results]
            start = time.perf_counter()
            scores = score_chunks(question.question, chunks, reranker)
            seconds.append(time.perf_counter() - start)
            for source, results in candidates.items():
                reranked = order_by_score(results, scores)
                column = name, source
                if question.expected:
                    old = first_hit_rank(results, spans[question.id])
                    new = first_hit_rank(reranked, spans[question.id])
                    before[column].append(old)
                    after[column].append(new)
                    answered_scores[column].append(reranked[0].score)
                    row.append(f"{old or '-'}>{new or '-'}")
                else:
                    unanswered_scores[column].append(reranked[0].score)
                    row.append(f"{reranked[0].score:.3f}")
        label = f"{question.id} {question.question}"
        if len(label) > LABEL - 2:
            label = label[: LABEL - 5] + "..."
        if not question.expected:
            print("\nno answer in the documents (best relevance score shown):")
        print(f"{label:<{LABEL}}" + "".join(f"{value:>{CELL}}" for value in row))

    total = sum(1 for question in questions if question.expected)
    print(f"\nBefore > after reranking, out of {total}. MRR uses the top 10.")
    print(f"{'strategy':<11}{'candidates':<11}{'top 1':>9}{f'top {TOP_N}':>9}{'top 10':>9}"
          f"{'MRR':>16}{f'in {CANDIDATES}':>7}")
    for column in columns:
        old, new = summarise(before[column]), summarise(after[column])
        counts = "".join(
            f"{str(old[f'top {k}']) + ' > ' + str(new[f'top {k}']):>9}" for k in (1, TOP_N, 10)
        )
        mrr = f"{old['MRR']:.3f} > {new['MRR']:.3f}"
        print(f"{column[0]:<11}{column[1]:<11}{counts}{mrr:>16}{new[f'top {CANDIDATES}']:>7}")

    if any(unanswered_scores.values()):
        print("\nBest relevance score per question: no answer, compared with answerable ones")
        print(f"{'strategy':<11}{'candidates':<11}{'no answer':>10}{'lowest':>9}"
              f"{'middle':>9}{'highest':>9}")
        for column in columns:
            found = answered_scores[column]
            if not found:
                continue
            missing = ", ".join(f"{score:.3f}" for score in unanswered_scores[column])
            print(f"{column[0]:<11}{column[1]:<11}{missing:>10}{min(found):>9.3f}"
                  f"{median(found):>9.3f}{max(found):>9.3f}")
    if seconds:
        print(f"\nreranking took {sum(seconds) / len(seconds):.2f} seconds per call on average")

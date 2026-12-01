"""Reranking: score each candidate together with the question and reorder them.

Searches compare a question and a chunk separately. A reranker reads the two
together, which is more precise but slower, so it only sees the candidates a
search returned.
"""

from dataclasses import dataclass

from ..indexing import index_text
from ..reranking import Reranker
from .results import Result, RetrievalError, check_request

TOP_N = 5  # how many reranked chunks go forward


@dataclass(frozen=True)
class RerankedResult(Result):
    """The score is the reranker's relevance score."""

    before_rank: int = 0  # position before reranking


def score_chunks(question: str, chunks: list[dict], reranker: Reranker) -> dict[str, float]:
    """A relevance score for each chunk ID. A repeated chunk is sent only once."""
    unique = list({chunk["chunk_id"]: chunk for chunk in chunks}.values())
    if not unique:
        return {}
    # The same text that both indexes use: heading path, then the chunk.
    scores = reranker(question, [index_text(chunk) for chunk in unique])
    if len(scores) != len(unique):
        raise RetrievalError(f"the reranker gave {len(scores)} scores for {len(unique)} chunks")
    return {chunk["chunk_id"]: score for chunk, score in zip(unique, scores)}


def order_by_score(candidates: list[Result], scores: dict[str, float]) -> list[RerankedResult]:
    ordered = sorted(candidates, key=lambda r: (-scores[r.chunk_id], r.chunk_id))
    return [
        RerankedResult(rank, scores[r.chunk_id], r.chunk, before_rank=r.rank)
        for rank, r in enumerate(ordered, 1)
    ]


def rerank(question: str, candidates: list[Result], reranker: Reranker) -> list[RerankedResult]:
    """All the candidates, most relevant first. The first TOP_N are the ones to use."""
    question = check_request(question, TOP_N)
    scores = score_chunks(question, [r.chunk for r in candidates], reranker)
    return order_by_score(candidates, scores)

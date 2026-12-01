"""Hybrid search: dense and keyword results merged by Reciprocal Rank Fusion (RRF).

A chunk earns weight / (60 + rank) from each list it appears in, and the points
are added. Ranks are used because cosine similarities and BM25 scores are on
unrelated scales. The fused score only orders results.

With the default weights, a chunk found by keyword search alone cannot overtake
any of the 20 dense results: 0.3 / 61 is less than 0.7 / 80.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ..embeddings import Embedder
from ..indexing import Indexes
from .dense import check_model, search_vector
from .results import Result, RetrievalError, check_request
from .sparse import keyword_search

RRF_C = 60  # the standard constant, not tuned here
CANDIDATES = 20  # taken from each search, and kept for the reranker
DENSE_WEIGHT = 0.7  # keyword search gets the rest


@dataclass(frozen=True)
class FusedResult(Result):
    dense_rank: int | None = None  # position in each list, None if not in it
    keyword_rank: int | None = None


def check_weight(dense_weight: float) -> None:
    if not 0 <= dense_weight <= 1:
        raise RetrievalError(
            "the dense weight must be from 0 to 1; keyword search gets the rest"
        )


def fuse(
    dense: list[Result],
    keyword: list[Result],
    dense_weight: float = DENSE_WEIGHT,
    limit: int = CANDIDATES,
) -> list[FusedResult]:
    """Merge two ranked lists into one, best first."""
    check_weight(dense_weight)
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    chunks: dict[str, dict] = {}
    for label, results, weight in (
        ("dense_rank", dense, dense_weight),
        ("keyword_rank", keyword, 1 - dense_weight),
    ):
        for result in results:
            chunk_id = result.chunk_id
            chunks[chunk_id] = result.chunk
            ranks.setdefault(chunk_id, {})[label] = result.rank
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (RRF_C + result.rank)
    # A chunk found only by a search with weight 0 earns nothing and is left out.
    order = sorted((i for i in scores if scores[i] > 0), key=lambda i: (-scores[i], i))
    return [
        FusedResult(rank, scores[i], chunks[i], **ranks[i])
        for rank, i in enumerate(order[:limit], 1)
    ]


def search_hybrid(
    indexes: Indexes,
    question: str,
    vector: Sequence[float] | None,
    dense_weight: float = DENSE_WEIGHT,
    k: int = CANDIDATES,
) -> list[FusedResult]:
    """Hybrid search for an already embedded question.

    `vector` is not used, and may be None, when the dense weight is 0.
    """
    question = check_request(question, k)
    check_weight(dense_weight)
    depth = max(CANDIDATES, k)
    dense = search_vector(indexes, vector, depth) if dense_weight > 0 else []
    keyword = keyword_search(indexes, question, depth)
    return fuse(dense, keyword, dense_weight, limit=k)


def hybrid_search(
    indexes: Indexes,
    question: str,
    embed: Embedder,
    model: str,
    dense_weight: float = DENSE_WEIGHT,
    k: int = CANDIDATES,
) -> list[FusedResult]:
    """The k best chunks by both searches. With dense weight 0 it costs nothing."""
    question = check_request(question, k)
    check_weight(dense_weight)
    vector = None
    if dense_weight > 0:
        check_model(indexes, model)
        (vector,) = embed([question])
    return search_hybrid(indexes, question, vector, dense_weight, k)

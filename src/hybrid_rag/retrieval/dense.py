"""Dense retrieval: the chunks whose embeddings are closest to the question's.

Closeness is cosine similarity. No minimum score is applied here: deciding that
nothing relevant was found belongs to later steps.

The search is exact: the question is compared with every stored vector. ChromaDB
only stores them. Its own approximate search sometimes missed a chunk at the edge
of the top 20 on 4096-number vectors, and with a few hundred chunks an exact
comparison takes a few milliseconds.
"""

from collections.abc import Sequence

import numpy as np

from ..embeddings import Embedder
from ..indexing import Indexes
from .results import DEFAULT_K, Result, RetrievalError, check_request


def check_model(indexes: Indexes, model: str) -> None:
    stored = (indexes.collection.metadata or {}).get("model")
    if stored != model:
        raise RetrievalError(
            f"the index was built with '{stored}' but the question would be embedded with "
            f"'{model}'. Vectors from different models cannot be compared: rebuild the "
            "index or change OPENROUTER_EMBEDDING_MODEL."
        )


def search_vector(indexes: Indexes, vector: Sequence[float], k: int = DEFAULT_K) -> list[Result]:
    """The k closest chunks to an already embedded question, most similar first.

    Similarities within a millionth of each other count as equal and are ordered by
    chunk ID, so that rounding noise cannot change the order.
    """
    stored = indexes.collection.get(include=["embeddings"])
    matrix = np.asarray(stored["embeddings"], dtype=float)
    query = np.asarray(vector, dtype=float)
    similarity = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
    scored = sorted(
        zip(similarity.tolist(), stored["ids"], strict=True),
        key=lambda pair: (-round(pair[0], 6), pair[1]),
    )[:k]
    chunks = {chunk["chunk_id"]: chunk for chunk in indexes.chunks}
    return [Result(rank, score, chunks[chunk_id]) for rank, (score, chunk_id) in enumerate(scored, 1)]


def dense_search(
    indexes: Indexes, question: str, embed: Embedder, model: str, k: int = DEFAULT_K
) -> list[Result]:
    """Embed the question as typed and return the k most similar chunks."""
    question = check_request(question, k)
    check_model(indexes, model)
    (vector,) = embed([question])
    return search_vector(indexes, vector, k)

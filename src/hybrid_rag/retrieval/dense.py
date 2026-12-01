"""Dense retrieval: the chunks whose embeddings are closest to the question's.

Closeness is cosine similarity. No minimum score is applied here: deciding that
nothing relevant was found belongs to later steps.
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
            "index or change EMBEDDING_MODEL."
        )


def search_vector(indexes: Indexes, vector: Sequence[float], k: int = DEFAULT_K) -> list[Result]:
    """The k closest chunks to an already embedded question, most similar first."""
    found = indexes.collection.query(
        query_embeddings=[list(vector)],
        n_results=min(k, indexes.collection.count()),
        include=["distances"],
    )
    # Chroma reports cosine distance, which is 1 minus the cosine similarity.
    scored = sorted(
        ((1 - distance, chunk_id)
         for chunk_id, distance in zip(found["ids"][0], found["distances"][0], strict=True)),
        key=lambda pair: (-pair[0], pair[1]),
    )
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


def exact_ids(indexes: Indexes, vector: Sequence[float], k: int = DEFAULT_K) -> set[str]:
    """The true k closest chunk IDs, by comparing with every stored vector.

    Chroma's search is approximate, so this is used to check it.
    """
    stored = indexes.collection.get(include=["embeddings"])
    matrix = np.asarray(stored["embeddings"], dtype=float)
    query = np.asarray(vector, dtype=float)
    similarity = matrix @ query / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(query))
    return {stored["ids"][i] for i in np.argsort(-similarity)[:k]}

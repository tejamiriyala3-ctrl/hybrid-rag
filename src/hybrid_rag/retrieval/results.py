"""The shape every kind of retrieval returns, so that results can be combined later."""

from dataclasses import dataclass

DEFAULT_K = 10


class RetrievalError(ValueError):
    """The search could not be run. The message says what to do."""


def check_request(question: str, k: int) -> str:
    """The question without surrounding space. Call this before anything costs money."""
    question = question.strip()
    if not question:
        raise RetrievalError("the question is empty")
    if k < 1:
        raise RetrievalError("k, the number of results, must be at least 1")
    return question


@dataclass(frozen=True)
class Result:
    rank: int  # 1 is the best
    score: float  # higher is better; its scale depends on the kind of search
    chunk: dict  # chunk_id, source_file, heading_path, page_number, text and the other labels

    @property
    def chunk_id(self) -> str:
        return self.chunk["chunk_id"]

"""Sparse (keyword) retrieval: the chunks BM25 scores highest for the question's words.

It runs entirely on this computer, with no embedding and no API key. BM25 scores
cannot be compared with cosine similarities, or even between two questions.
"""

from ..indexing import Indexes, index_text, keyword_terms
from .results import DEFAULT_K, Result, check_request


def keyword_search(indexes: Indexes, question: str, k: int = DEFAULT_K) -> list[Result]:
    """Up to k chunks that share a word with the question, highest score first.

    The list is empty if the question holds only common words or unknown ones.
    """
    question = check_request(question, k)
    terms = keyword_terms(question)
    scores = indexes.bm25.get_scores(terms)
    # Filtered by shared words, not by score: the library gives a word found in
    # exactly half of the chunks a score of 0.
    found = [
        (float(score), chunk)
        for score, chunk, words in zip(
            scores, indexes.chunks, indexes.bm25.doc_freqs, strict=True
        )
        if any(term in words for term in terms)
    ]
    found.sort(key=lambda pair: (-pair[0], pair[1]["chunk_id"]))
    return [Result(rank, score, chunk) for rank, (score, chunk) in enumerate(found[:k], 1)]


def matched_words(question: str, chunk: dict) -> list[str]:
    """The question's words that appear in the chunk, to show why it was found."""
    words = set(keyword_terms(index_text(chunk)))
    return [term for term in dict.fromkeys(keyword_terms(question)) if term in words]

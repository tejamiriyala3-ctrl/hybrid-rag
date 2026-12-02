"""The saved copy of embeddings: the same text is never sent twice."""

import pytest

from hybrid_rag.embeddings import CachedEmbedder, EmbeddingError, cache_path


class Counting:
    """Embeds a text as [its length, its first letter] and remembers every request."""

    def __init__(self, model="model-a"):
        self.model = model
        self.requests = []

    def __call__(self, texts):
        self.requests.append(list(texts))
        return [[float(len(text)), float(ord(text[0]))] for text in texts]


def cached(tmp_path, inner=None, **settings):
    inner = inner or Counting()
    return inner, CachedEmbedder(inner, tmp_path / "cache" / "embeddings.sqlite", **settings)


def test_a_text_is_sent_once_and_then_reused(tmp_path):
    inner, embed = cached(tmp_path)

    assert embed(["ab", "c"]) == [[2.0, 97.0], [1.0, 99.0]]
    assert embed(["c", "ab"]) == [[1.0, 99.0], [2.0, 97.0]]  # same answers, in the new order

    assert inner.requests == [["ab", "c"]]
    assert (embed.sent, embed.reused) == (2, 2)


def test_only_new_texts_are_sent(tmp_path):
    inner, embed = cached(tmp_path)
    embed(["one", "two"])
    embed(["two", "three", "one"])
    assert inner.requests == [["one", "two"], ["three"]]


def test_a_repeated_text_in_one_request_is_sent_once(tmp_path):
    inner, embed = cached(tmp_path)
    assert embed(["x", "y", "x"]) == [[1.0, 120.0], [1.0, 121.0], [1.0, 120.0]]
    assert inner.requests == [["x", "y"]]


def test_the_copy_survives_a_restart(tmp_path):
    first, embed = cached(tmp_path)
    embed(["kept"])
    embed.close()

    second, again = cached(tmp_path)
    assert again(["kept"]) == [[4.0, 107.0]]
    assert second.requests == []


def test_another_model_does_not_borrow_the_copy(tmp_path):
    _, embed = cached(tmp_path, Counting("model-a"))
    embed(["text"])
    embed.close()

    other, again = cached(tmp_path, Counting("model-b"))
    again(["text"])
    assert other.requests == [["text"]]


def test_progress_is_saved_when_a_run_fails_halfway(tmp_path):
    class FailsOnSecondBatch(Counting):
        def __call__(self, texts):
            if self.requests:
                raise EmbeddingError("rate limit")
            return super().__call__(texts)

    failing, embed = cached(tmp_path, FailsOnSecondBatch(), batch_size=2)
    with pytest.raises(EmbeddingError):
        embed(["a", "b", "c", "d"])
    embed.close()

    working, again = cached(tmp_path, batch_size=2)
    again(["a", "b", "c", "d"])
    assert working.requests == [["c", "d"]]  # the first two were kept


def test_a_wrong_number_of_vectors_is_an_error(tmp_path):
    inner = Counting()
    broken = lambda texts: inner(texts)[:-1]  # noqa: E731
    broken.model = "model-a"
    _, embed = cached(tmp_path, broken)
    with pytest.raises(EmbeddingError, match="expected 2 vectors, got 1"):
        embed(["a", "b"])


def test_nothing_to_embed_means_no_request(tmp_path):
    inner, embed = cached(tmp_path)
    assert embed([]) == [] and inner.requests == []


def test_the_copy_lives_in_the_data_folder(tmp_path):
    assert cache_path(tmp_path) == tmp_path / "cache" / "embeddings.sqlite"

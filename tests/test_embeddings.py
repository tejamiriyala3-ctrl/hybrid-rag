"""The OpenRouter client, tested against a pretend server (no key, no network)."""

import json

import httpx2  # the web library the openai package is built on
import openai
import pytest

from hybrid_rag.embeddings import BASE_URL, EmbeddingError, OpenRouterEmbedder


def embedder_with(handler, **settings):
    client = openai.OpenAI(
        base_url=BASE_URL,
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return OpenRouterEmbedder(client=client, **settings)


def test_sends_batches_and_returns_vectors_in_input_order():
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append((str(request.url), body))
        data = [
            {"object": "embedding", "index": i, "embedding": [float(len(text))]}
            for i, text in enumerate(body["input"])
        ]
        return httpx2.Response(200, json={
            "object": "list", "model": body["model"], "data": data[::-1],  # out of order
            "usage": {"prompt_tokens": 5, "total_tokens": 5, "cost": 0.25},
        })

    embed = embedder_with(handler, batch_size=2, model="openai/text-embedding-3-small")

    assert embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert [url for url, _ in requests] == ["https://openrouter.ai/api/v1/embeddings"] * 2
    assert requests[0][1] == {
        "model": "openai/text-embedding-3-small", "input": ["a", "bb"], "encoding_format": "float",
    }
    assert (embed.tokens, embed.cost) == (10, 0.5)


@pytest.mark.parametrize(("status", "hint"), [(401, "API key"), (402, "credits")])
def test_errors_explain_what_to_do(status, hint):
    embed = embedder_with(
        lambda request: httpx2.Response(status, json={"error": {"code": status, "message": "no"}})
    )
    with pytest.raises(EmbeddingError, match=hint):
        embed(["a"])


def test_missing_vectors_are_reported():
    embed = embedder_with(
        lambda request: httpx2.Response(200, json={"error": {"code": 502, "message": "upstream"}})
    )
    with pytest.raises(EmbeddingError, match="got 0"):
        embed(["a"])


def test_missing_key_is_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(EmbeddingError, match="OPENROUTER_API_KEY"):
        OpenRouterEmbedder(env_file=tmp_path / ".env")

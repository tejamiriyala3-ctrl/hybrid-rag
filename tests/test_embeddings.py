"""The OpenRouter embedder, tested against a pretend server (no key, no network)."""

import json

import httpx2  # the web library the openai package is built on
import openai
import pytest

from hybrid_rag.embeddings import DEFAULT_MODEL, EmbeddingError, OpenRouterEmbedder
from hybrid_rag.openrouter import BASE_URL, api_keys


def embedder_with(handler, sleeps=None, keys=1, **settings):
    """An embedder whose keys are "key-1", "key-2" ..., all talking to the same pretend server."""
    settings.setdefault("sleep", (sleeps if sleeps is not None else []).append)
    clients = [
        openai.OpenAI(
            base_url=BASE_URL,
            api_key=f"key-{number}",
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        )
        for number in range(1, keys + 1)
    ]
    return OpenRouterEmbedder(clients=clients, **settings)


DAILY = {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day. Add 10 credits",
                   "metadata": {"headers": {"X-RateLimit-Reset": "1796256000000"}}}}


def key_of(request):
    return request.headers["authorization"].removeprefix("Bearer ")


def vectors_reply(request):
    texts = json.loads(request.content)["input"]
    data = [{"object": "embedding", "index": i, "embedding": [float(len(t))]} for i, t in enumerate(texts)]
    return httpx2.Response(200, json={"object": "list", "model": "m", "data": data})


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

    embed = embedder_with(handler, batch_size=2, model="some/model")

    assert embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert [url for url, _ in requests] == ["https://openrouter.ai/api/v1/embeddings"] * 2
    assert requests[0][1] == {"model": "some/model", "input": ["a", "bb"], "encoding_format": "float"}
    assert (embed.tokens, embed.cost) == (10, 0.5)


def test_the_free_nvidia_model_is_the_default(monkeypatch):
    monkeypatch.delenv("OPENROUTER_EMBEDDING_MODEL", raising=False)
    assert embedder_with(lambda request: None).model == DEFAULT_MODEL == "nvidia/nemotron-3.5-embed-8b:free"


def test_the_model_can_be_chosen_in_the_settings(monkeypatch):
    monkeypatch.setenv("OPENROUTER_EMBEDDING_MODEL", "some/other-model")
    assert embedder_with(lambda request: None).model == "some/other-model"


def screening_server(refused, requests):
    """Refuses a whole request if any text in it contains a word in `refused`."""

    def handler(request):
        texts = json.loads(request.content)["input"]
        requests.append(texts)
        if any(word in text for text in texts for word in refused):
            return httpx2.Response(422, json={"error": {"code": 422, "message": "input rejected"}})
        data = [{"object": "embedding", "index": i, "embedding": [float(len(t))]} for i, t in enumerate(texts)]
        return httpx2.Response(200, json={"object": "list", "model": "m", "data": data})

    return handler


def test_a_text_the_safety_screen_refuses_is_found_and_sent_with_a_small_edit():
    requests = []
    embed = embedder_with(screening_server(["data:"], requests))

    vectors = embed(["alpha", "send form data: now", "gamma"])

    assert vectors == [[5.0], [20.0], [5.0]]  # in the original order; the edited text is one longer
    assert ["send form data : now"] in requests  # the space before the colon
    assert ["send form data: now"] in requests  # found by halving, then refused on its own


def test_a_text_refused_even_after_the_edit_is_named():
    embed = embedder_with(screening_server(["data:", "data :"], []))
    with pytest.raises(EmbeddingError, match="refused this text.*send form data"):
        embed(["fine", "send form data: now"])


def test_a_refused_request_is_not_confused_with_a_rate_limit():
    sleeps = []
    embed = embedder_with(screening_server(["bad"], []), sleeps)
    with pytest.raises(EmbeddingError):
        embed(["bad"])
    assert sleeps == []


def test_a_spare_key_takes_over_at_once_when_the_first_reaches_its_daily_limit():
    used, sleeps = [], []

    def handler(request):
        used.append(key_of(request))
        if key_of(request) == "key-1":
            return httpx2.Response(429, json=DAILY)
        return vectors_reply(request)

    embed = embedder_with(handler, sleeps, keys=2, batch_size=1)

    assert embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert used == ["key-1", "key-2", "key-2", "key-2"]  # key 1 is not tried again in this run
    assert sleeps == []  # no waiting: a daily limit cannot be waited out


def test_when_every_key_is_used_up_the_error_says_when_it_ends():
    sleeps = []
    embed = embedder_with(lambda request: httpx2.Response(429, json=DAILY), sleeps, keys=2)
    with pytest.raises(EmbeddingError, match="All 2 OpenRouter keys.*ends at.*OPENROUTER_API_KEY_2"):
        embed(["a"])
    assert sleeps == []


def test_with_one_key_the_error_names_the_daily_limit():
    embed = embedder_with(lambda request: httpx2.Response(429, json=DAILY))
    with pytest.raises(EmbeddingError, match="The OpenRouter key has used the daily limit"):
        embed(["a"])


def test_a_per_minute_limit_is_waited_out_on_the_same_key_not_skipped():
    used, sleeps = [], []

    def handler(request):
        used.append(key_of(request))
        if len(used) == 1:
            return httpx2.Response(429, json={"error": {"code": 429, "message": "slow down"}})
        return vectors_reply(request)

    embed = embedder_with(handler, sleeps, keys=2)
    assert embed(["a"]) == [[1.0]]
    assert used == ["key-1", "key-1"] and sleeps == [10]


def test_a_rejected_spare_key_is_named():
    def handler(request):
        if key_of(request) == "key-1":
            return httpx2.Response(429, json=DAILY)
        return httpx2.Response(401, json={"error": {"code": 401, "message": "bad"}})

    with pytest.raises(EmbeddingError, match="API key number 2"):
        embedder_with(handler, keys=2)(["a"])


def test_a_rate_limit_is_waited_out():
    attempts, sleeps = [], []

    def handler(request):
        attempts.append(1)
        if len(attempts) <= 2:
            return httpx2.Response(429, json={"error": {"code": 429, "message": "slow down"}})
        body = json.loads(request.content)
        data = [{"object": "embedding", "index": i, "embedding": [1.0]} for i, _ in enumerate(body["input"])]
        return httpx2.Response(200, json={"object": "list", "model": "m", "data": data})

    assert embedder_with(handler, sleeps)(["a"]) == [[1.0]]
    assert sleeps == [10, 20]


def test_giving_up_on_a_rate_limit_says_so():
    sleeps = []
    embed = embedder_with(
        lambda request: httpx2.Response(429, json={"error": {"code": 429, "message": "no"}}), sleeps
    )
    with pytest.raises(EmbeddingError, match="stayed limited"):
        embed(["a"])
    assert sleeps == [10, 20, 40, 60, 60]


@pytest.mark.parametrize(
    ("status", "hint"),
    [(401, "API key"), (402, "credits"), (429, "rate limiting"), (410, "no longer offers"),
     (404, "no longer offers"), (500, "error 500")],
)
def test_errors_explain_what_to_do(status, hint):
    embed = embedder_with(
        lambda request: httpx2.Response(status, json={"error": {"code": status, "message": "no"}})
    )
    with pytest.raises(EmbeddingError, match=hint):
        embed(["a"])


def test_a_retired_model_says_to_rebuild():
    embed = embedder_with(
        lambda request: httpx2.Response(410, json={"error": {"code": 410, "message": "gone"}}),
        model="nvidia/old:free",
    )
    with pytest.raises(EmbeddingError, match="nvidia/old:free.*rebuild"):
        embed(["a"])


def test_no_connection_is_reported():
    def handler(request):
        raise httpx2.ConnectError("offline", request=request)

    with pytest.raises(EmbeddingError, match="connection"):
        embedder_with(handler)(["a"])


def test_missing_vectors_are_reported():
    embed = embedder_with(
        lambda request: httpx2.Response(200, json={"error": {"code": 502, "message": "upstream"}})
    )
    with pytest.raises(EmbeddingError, match="got 0"):
        embed(["a"])


def test_missing_key_is_reported(tmp_path):
    with pytest.raises(EmbeddingError, match="OPENROUTER_API_KEY"):
        OpenRouterEmbedder(env_file=tmp_path / ".env")


def test_every_key_in_the_settings_is_used_in_order_without_repeats(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "first")
    monkeypatch.setenv("OPENROUTER_API_KEY_2", "second")
    monkeypatch.setenv("OPENROUTER_API_KEY_3", "first")  # a repeat
    monkeypatch.setenv("OPENROUTER_API_KEY_4", "  ")  # empty
    assert api_keys(tmp_path / ".env") == ["first", "second"]
    assert [c.api_key for c in OpenRouterEmbedder(env_file=tmp_path / ".env").clients] == ["first", "second"]

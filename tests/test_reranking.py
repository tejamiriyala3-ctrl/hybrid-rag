"""The OpenRouter reranker, tested against a pretend server (no key, no network)."""

import json

import httpx2  # the web library the openai package is built on
import openai
import pytest

from hybrid_rag.embeddings import BASE_URL
from hybrid_rag.reranking import DEFAULT_MODEL, OpenRouterReranker, RerankError


def reranker_with(handler, **settings):
    client = openai.OpenAI(
        base_url=BASE_URL,
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return OpenRouterReranker(client=client, **settings)


def replying(body, status=200):
    return reranker_with(lambda request: httpx2.Response(status, json=body))


def result(index, score):
    return {"index": index, "relevance_score": score, "document": {"text": "..."}}


def test_asks_for_every_score_and_returns_them_in_the_order_sent(monkeypatch):
    monkeypatch.delenv("RERANK_MODEL", raising=False)
    requests = []

    def handler(request):
        requests.append((str(request.url), json.loads(request.content)))
        return httpx2.Response(200, json={
            "model": "another-name",  # the service may answer with its own model name
            "results": [result(2, 0.9), result(0, 0.5), result(1, 0.1)],  # best first
            "usage": {"total_tokens": 40, "cost": 0.25},
        })

    rerank = reranker_with(handler)

    assert rerank("why?", ["a", "b", "c"]) == [0.5, 0.1, 0.9]
    assert rerank("why?", ["a", "b", "c"]) == [0.5, 0.1, 0.9]
    assert requests[0] == (
        "https://openrouter.ai/api/v1/rerank",
        {"model": DEFAULT_MODEL, "query": "why?", "documents": ["a", "b", "c"], "top_n": 3},
    )
    assert (rerank.calls, rerank.tokens, rerank.cost) == (2, 80, 0.5)


def test_the_model_can_be_chosen_in_the_settings(monkeypatch):
    monkeypatch.setenv("RERANK_MODEL", "some/other-reranker")
    assert replying({}).model == "some/other-reranker"


def test_no_documents_means_no_request():
    def handler(request):
        raise AssertionError("nothing should be sent")

    assert reranker_with(handler)("why?", []) == []


@pytest.mark.parametrize(
    "results",
    [
        [result(0, 0.5)],  # one missing
        [result(0, 0.5), result(0, 0.4)],  # the same one twice
        [result(0, 0.5), result(2, 0.4)],  # out of range
        [result(0, 0.5), result(1, 0.4), result(1, 0.3)],  # one too many
        [{"index": 0}, {"index": 1}],  # no scores
    ],
)
def test_incomplete_or_confused_replies_are_reported(results):
    with pytest.raises(RerankError):
        replying({"results": results})("why?", ["a", "b"])


def test_an_error_inside_a_successful_reply_is_passed_on():
    with pytest.raises(RerankError, match="upstream"):
        replying({"error": {"code": 502, "message": "upstream"}})("why?", ["a"])


@pytest.mark.parametrize(
    ("status", "hint"),
    [(401, "API key"), (402, "credits"), (400, "does not exist"), (500, "500")],
)
def test_errors_explain_what_to_do(status, hint):
    body = {"error": {"code": status, "message": "Model x does not exist"}}
    with pytest.raises(RerankError, match=hint):
        replying(body, status)("why?", ["a"])


def test_no_connection_is_reported():
    def handler(request):
        raise httpx2.ConnectError("offline", request=request)

    with pytest.raises(RerankError, match="connection"):
        reranker_with(handler)("why?", ["a"])


def test_missing_key_is_reported(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RerankError, match="OPENROUTER_API_KEY"):
        OpenRouterReranker(env_file=tmp_path / ".env")

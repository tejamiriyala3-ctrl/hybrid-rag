"""The chain of free models, tested against a pretend server (no key, no network)."""

import json

import httpx2  # the web library the openai package is built on
import openai
import pytest

from hybrid_rag.llm import DEFAULT_MODELS, ChatChain, ChatError, clean_reply, free_text_models
from hybrid_rag.openrouter import BASE_URL

DAILY = {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day. Add 10 credits",
                   "metadata": {"headers": {"X-RateLimit-Reset": "1796256000000"}}}}
MINUTE = {"error": {"code": 429, "message": "Rate limit exceeded: too many requests"}}
MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "question"}]


def good(text, model="served/model", finish="stop"):
    return httpx2.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": text}}],
    })


def failing(status, body=None):
    return httpx2.Response(status, json=body or {"error": {"code": status, "message": "no"}})


def chain_with(answer, keys=1, models=("a", "b"), listed=None, sleeps=None, **settings):
    """`answer(model, key, body)` gives the response for each chat request."""
    requests = []

    def handler(request):
        if request.url.path.endswith("/models"):
            if listed is None:
                return failing(500)
            return httpx2.Response(200, json={"data": [{"id": m} for m in listed]})
        body = json.loads(request.content)
        key = request.headers["authorization"].removeprefix("Bearer ")
        requests.append((body["model"], key, body))
        return answer(body["model"], key, body)

    clients = [
        openai.OpenAI(base_url=BASE_URL, api_key=f"key-{n}", max_retries=0,
                      http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
        for n in range(1, keys + 1)
    ]
    chain = ChatChain(clients, list(models), sleep=(sleeps if sleeps is not None else []).append, **settings)
    return chain, requests


def test_the_first_model_answers_and_the_real_model_name_is_reported():
    chain, requests = chain_with(lambda model, key, body: good("Yes [1]."))
    reply = chain(MESSAGES)
    assert (reply.text, reply.model, reply.key_number, reply.skipped) == ("Yes [1].", "served/model", 1, ())
    assert requests[0][0] == "a"
    assert requests[0][2]["temperature"] == 0 and requests[0][2]["messages"] == MESSAGES


def test_a_per_minute_limit_moves_to_the_next_model_at_once():
    sleeps = []
    chain, requests = chain_with(
        lambda model, key, body: failing(429, MINUTE) if model == "a" else good("ok"), sleeps=sleeps
    )
    reply = chain(MESSAGES)
    assert [m for m, _, _ in requests] == ["a", "b"] and sleeps == []
    assert reply.skipped == ("a: rate limited",)


def test_a_daily_limit_moves_to_the_next_key_with_the_same_model():
    sleeps = []
    chain, requests = chain_with(
        lambda model, key, body: failing(429, DAILY) if key == "key-1" else good("ok"), keys=2, sleeps=sleeps
    )
    reply = chain(MESSAGES)
    assert [(m, k) for m, k, _ in requests] == [("a", "key-1"), ("a", "key-2")]
    assert (reply.key_number, sleeps) == (2, [])
    chain(MESSAGES)  # key 1 is not tried again
    assert [k for _, k, _ in requests[2:]] == ["key-2"]


def test_a_retired_model_is_skipped_and_named():
    chain, _ = chain_with(lambda model, key, body: failing(410) if model == "a" else good("ok"))
    assert chain(MESSAGES).skipped == ("a: error 410",)


def test_a_model_missing_from_the_listing_costs_no_request():
    chain, requests = chain_with(lambda model, key, body: good("ok"), listed=["b"])
    reply = chain(MESSAGES)
    assert [m for m, _, _ in requests] == ["b"]
    assert reply.skipped == ("a: no longer offered by OpenRouter",)


def test_empty_and_thinking_only_replies_move_on():
    replies = {"a": good("   ", finish="length"), "b": good("<think>hmm, let me see"), "c": good("Done [1].")}
    chain, _ = chain_with(lambda model, key, body: replies[model], models=("a", "b", "c"))
    reply = chain(MESSAGES)
    assert reply.text == "Done [1]."
    assert reply.skipped == ("a: empty reply (length)", "b: empty reply (stop)")


def test_thinking_is_removed_from_a_good_reply():
    assert clean_reply("<think>maybe\nso</think>\nAnswer [1].") == "Answer [1]."
    assert clean_reply(None) == ""


def test_a_rejected_key_is_named():
    chain, _ = chain_with(lambda model, key, body: failing(401))
    with pytest.raises(ChatError, match="API key number 1"):
        chain(MESSAGES)


def test_when_every_key_is_used_up_the_error_says_so():
    chain, _ = chain_with(lambda model, key, body: failing(429, DAILY), keys=2)
    with pytest.raises(ChatError, match="All 2 OpenRouter keys.*ends at"):
        chain(MESSAGES)


def test_when_every_model_fails_each_reason_is_listed_and_nothing_is_waited_for():
    sleeps = []
    chain, requests = chain_with(lambda model, key, body: failing(500), sleeps=sleeps)
    with pytest.raises(ChatError, match="a: error 500; b: error 500"):
        chain(MESSAGES)
    assert sleeps == [] and len(requests) == 2


def test_when_every_model_is_only_rate_limited_it_waits_a_minute_once():
    sleeps = []
    chain, requests = chain_with(lambda model, key, body: failing(429, MINUTE), sleeps=sleeps)
    with pytest.raises(ChatError, match="rate limited"):
        chain(MESSAGES)
    assert sleeps == [60] and len(requests) == 4


def test_the_number_of_requests_per_question_is_capped():
    chain, requests = chain_with(lambda model, key, body: failing(500), models=list("abcdef"), max_requests=3)
    with pytest.raises(ChatError):
        chain(MESSAGES)
    assert len(requests) == 3 and chain.requests == 3


def test_a_refused_prompt_is_sent_again_with_a_small_edit():
    def answer(model, key, body):
        return failing(422) if "data:" in body["messages"][1]["content"] else good("ok")

    messages = [MESSAGES[0], {"role": "user", "content": "How to send form data: now?"}]
    chain, requests = chain_with(answer)
    assert chain(messages).text == "ok"
    assert [m for m, _, _ in requests] == ["a", "a"]  # the same model, not the next one
    assert "form data : now" in requests[1][2]["messages"][1]["content"]


def test_a_prompt_refused_even_after_the_edit_moves_on():
    chain, requests = chain_with(lambda model, key, body: failing(422) if model == "a" else good("ok"))
    assert chain(MESSAGES).skipped == ("a: error 422",)
    assert [m for m, _, _ in requests] == ["a", "a", "b"]


def test_the_models_come_from_the_settings_or_the_default_list(monkeypatch):
    clients = [openai.OpenAI(base_url=BASE_URL, api_key="k")]
    assert ChatChain(clients).models == list(DEFAULT_MODELS)
    monkeypatch.setenv("ANSWER_MODELS", " one:free , two:free ,")
    assert ChatChain(clients).models == ["one:free", "two:free"]


def test_the_default_list_is_free_models_only():
    assert all(m.endswith(":free") or m == "openrouter/free" for m in DEFAULT_MODELS)


def test_missing_key_is_reported(tmp_path):
    with pytest.raises(ChatError, match="OPENROUTER_API_KEY"):
        ChatChain(env_file=tmp_path / ".env")


def test_free_text_models_are_listed_largest_first():
    data = {"data": [
        {"id": "paid/model", "context_length": 9, "pricing": {"prompt": "0.1", "completion": "0.2"},
         "architecture": {"output_modalities": ["text"]}},
        {"id": "a/small:free", "context_length": 10, "architecture": {"output_modalities": ["text"]}},
        {"id": "b/big:free", "context_length": 99, "architecture": {"output_modalities": ["text"]}},
        {"id": "c/audio", "context_length": 500, "pricing": {"prompt": "0", "completion": "0"},
         "architecture": {"output_modalities": ["text", "audio"]}},
    ]}
    client = openai.OpenAI(
        base_url=BASE_URL, api_key="k",
        http_client=httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json=data))),
    )
    assert free_text_models(client) == [("b/big:free", 99), ("a/small:free", 10)]


def test_the_reply_limit_sent_with_each_request_is_the_chains_own():
    chain, requests = chain_with(lambda model, key, body: good("ok"))
    chain(MESSAGES)
    chain.avoiding("zzz", max_tokens=4000)(MESSAGES)
    assert [body["max_tokens"] for _, _, body in requests] == [1000, 4000]

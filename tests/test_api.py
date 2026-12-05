"""Step 16: the web service, with pretend models and a real (tiny) index. No network."""

import hashlib
import json
import socket
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hybrid_rag.answer import DECLINE
from hybrid_rag.api import Service, create_app
from hybrid_rag.api.service import IndexingBusy
from hybrid_rag.chunking import ChunkingConfig, build_chunks
from hybrid_rag.embeddings import EmbeddingError
from hybrid_rag.indexing import build_index
from hybrid_rag.ingestion import ingest_path
from hybrid_rag.llm import ChatReply

MODEL = "fake-embedding"
DIMENSIONS = 16
GOOD_JUDGE = {
    "pairs": [{"pair": 1, "verdict": "supported", "reason": "it says so"}],
    "parts": [{"part": "the pool answer", "status": "addressed"}],
}


class FakeEmbedder:
    """A vector from the words of a text, so similar texts are close and any text can be embedded."""

    model = MODEL
    sent = reused = 0
    fail = False

    def __call__(self, texts):
        if self.fail:
            raise EmbeddingError("every key has used its daily limit; resets at 05:30")
        self.sent += len(texts)
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text):
        vector = [0.0] * DIMENSIONS
        for word in text.lower().split():
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
        return vector if any(vector) else [1.0] + [0.0] * (DIMENSIONS - 1)


class FakeReranker:
    """Scores a text by how many question words it holds."""

    calls = 0
    cost = 0.0
    model = "fake-reranker"

    def __call__(self, question, documents):
        self.calls += 1
        words = set(question.lower().replace("?", "").split())
        return [min(1.0, len(words & set(text.lower().split())) / max(len(words), 1) * 2) for text in documents]


class FakeChat:
    requests = 0
    models = ["fake/model:free"]

    def __init__(self, answer="The pool answer is yes [1].", judge=None):
        self.answer, self.judge = answer, GOOD_JUDGE if judge is None else judge

    def __call__(self, messages):
        self.requests += 1
        if "Reply with only a JSON object" in messages[0]["content"]:
            return ChatReply(json.dumps(self.judge), "judge/model:free", 1)
        return ChatReply(self.answer, "writer/model:free", 1, ("busy/model:free: rate limited",))


NOTES = "# Pool\n\nThe pool answer is yes. The pool size is ten.\n\n# Colours\n\nThe sky is blue today."


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    page = tmp_path / "guide.md"
    page.write_text(NOTES)
    ingest_path(page, folder)
    build_chunks(folder, ChunkingConfig("structure"))
    build_index(folder, "structure", FakeEmbedder(), MODEL)
    return folder


def make(data, chat=None, **kwargs):
    embed = FakeEmbedder()
    service = Service(data, embedder=embed, reranker=FakeReranker(), chat=chat or FakeChat())
    return TestClient(create_app(service, **{"api_token": "", "rate_limit": 0, **kwargs})), service, embed


def ask(client, question="What is the pool answer?", **extra):
    return client.post("/v1/ask", json={"question": question, **extra})


# --- asking ---


def test_a_question_gets_an_answer_with_sources_verification_confidence_and_usage(data):
    client, _, _ = make(data)
    reply = ask(client)
    assert reply.status_code == 200
    body = reply.json()
    assert body["answered"] and body["answer"] == "The pool answer is yes [1]."
    assert body["cited"] == [1] and body["invalid_citations"] == []
    first = body["sources"][0]
    assert first["number"] == 1 and first["cited"] and first["source_file"] == "guide.md"
    assert "pool answer is yes" in first["text"] and 0 <= first["relevance"] <= 1
    assert body["verification"]["counts"]["verified"] == 1
    assert body["verification"]["claims"][0]["sources"][0]["verdict"] == "supported"
    assert body["confidence"]["coverage"] == 1.0 and body["confidence"]["completeness"] == 1.0
    assert body["confidence"]["total"] is not None and not body["confidence"]["incomplete"]
    assert body["models"] == {"answer": "writer/model:free", "judge": "judge/model:free",
                              "skipped": ["busy/model:free: rate limited"]}
    assert body["usage"]["free_requests"] == 2 and body["usage"]["rerank_calls"] == 1
    assert body["strategy"] == "structure" and body["search"] == "hybrid" and body["warnings"] == []


def test_verify_false_skips_the_judge_and_leaves_coverage_unknown(data):
    client, _, _ = make(data)
    body = ask(client, verify=False).json()
    assert body["verification"] is None and body["usage"]["free_requests"] == 1
    assert body["confidence"]["coverage"] is None and body["confidence"]["incomplete"]
    assert body["confidence"]["retrieval"] == body["sources"][0]["relevance"]


def test_dense_search_is_accepted_and_returns_sources(data):
    client, _, _ = make(data)
    body = ask(client, search="dense").json()
    assert body["search"] == "dense" and body["sources"]


def test_a_question_the_documents_do_not_hold_is_a_refusal_not_an_error(data):
    client, _, _ = make(data)
    reply = ask(client, "What is a transformer attention mechanism?")
    body = reply.json()
    assert reply.status_code == 200 and not body["answered"] and body["answer"] is None
    assert body["refusal"]["reason"] == "low_retrieval" and body["refusal"]["passages"]
    assert "transformer" in body["refusal"]["missing_terms"]
    assert body["sources"] and body["usage"]["free_requests"] == 0  # the answer model was never asked


def test_a_model_decline_is_a_refusal_too(data):
    client, _, _ = make(data, chat=FakeChat(answer=DECLINE))
    body = ask(client, min_confidence=0.0).json()
    assert not body["answered"] and body["refusal"]["reason"] == "model_declined"
    assert body["verification"] is None


def test_the_minimum_confidence_can_be_set_per_question(data):
    client, _, _ = make(data)
    question = "Tell me about the pool"  # a middling match: relevance 0.8 with the pretend reranker
    assert ask(client, question, min_confidence=0.5).json()["answered"] is True
    refused = ask(client, question, min_confidence=0.9).json()
    assert refused["refusal"]["reason"] == "low_retrieval" and refused["refusal"]["threshold"] == 0.9
    assert ask(client, min_confidence=1.5).status_code == 422


def test_bad_questions_and_unknown_options_are_422_with_the_fields_named(data):
    client, _, _ = make(data)
    for body in ({"question": ""}, {"question": "x" * 2001}, {}, {"question": "hi", "strategy": "nope"},
                 {"question": "hi", "search": "keyword"}):
        reply = client.post("/v1/ask", json=body)
        assert reply.status_code == 422 and reply.json()["error"]["code"] == "invalid_request"
    assert client.post("/v1/ask", json={"question": "   "}).status_code == 422


def test_an_unbuilt_strategy_is_503_and_says_what_to_run(data):
    client, _, _ = make(data)
    reply = ask(client, strategy="fixed")
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "index_not_ready"
    assert "python -m hybrid_rag.indexing --strategy fixed" in reply.json()["error"]["message"]


def test_an_embedding_service_that_is_down_is_503_with_the_reason(data):
    client, _, embed = make(data)
    embed.fail = True
    reply = ask(client, "a question that is not saved")
    assert reply.status_code == 503 and "05:30" in reply.json()["error"]["message"]


def test_every_error_has_the_same_shape(data):
    client, _, _ = make(data)
    for reply in (client.get("/nothing"), client.delete("/v1/ask"), ask(client, "")):
        error = reply.json()["error"]
        assert set(error) == {"code", "message", "detail"}


def test_the_rate_limit_turns_away_the_extra_question_and_says_when_to_retry(data):
    client, _, _ = make(data, rate_limit=2)
    assert ask(client).status_code == 200 and ask(client).status_code == 200
    reply = ask(client)
    assert reply.status_code == 429 and reply.json()["error"]["code"] == "rate_limited"
    assert int(reply.headers["Retry-After"]) >= 1
    assert client.get("/v1/documents").status_code == 200  # only questions are limited


def test_the_answer_model_is_not_asked_by_the_documents_or_health_routes(data):
    client, _, _ = make(data)
    chat = FakeChat()
    client2, _, _ = make(data, chat=chat)
    client2.get("/v1/documents")
    client2.get("/v1/health")
    assert chat.requests == 0


# --- documents and health ---


def test_the_documents_are_listed_with_chunks_per_strategy(data):
    client, _, _ = make(data)
    body = client.get("/v1/documents").json()
    (document,) = body["documents"]
    assert document["source_file"] == "guide.md" and document["records"] >= 1 and document["characters"] > 0
    assert document["chunks"]["structure"] >= 1 and "fixed" not in document["chunks"]
    assert body["strategies"]["structure"]["indexed"] and not body["strategies"]["fixed"]["indexed"]
    assert body["strategies"]["structure"]["embedding_model"] == MODEL


def test_health_reports_readiness_without_calling_any_model(data, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    client, _, _ = make(data, api_token="secret", rate_limit=7)
    body = client.get("/v1/health").json()
    assert body["ready"] and body["status"] == "ok" and body["api_keys"] == 1
    assert body["ingest_needs_token"] is True and body["rate_limit_per_minute"] == 7
    assert body["embedding_model"] == MODEL and body["answer_models"] == ["fake/model:free"]


def test_health_is_degraded_when_nothing_is_indexed(tmp_path):
    client = TestClient(create_app(Service(tmp_path / "empty", embedder=FakeEmbedder(), reranker=FakeReranker(),
                                           chat=FakeChat()), api_token="", rate_limit=0))
    body = client.get("/v1/health").json()
    assert not body["ready"] and body["status"] == "degraded"
    assert client.get("/v1/documents").json() == {"documents": [], "strategies": {
        s: {"indexed": False, "chunks": 0, "embedding_model": None} for s in ("fixed", "structure", "semantic")}}


# --- adding a document ---


def upload(client, name, content, strategy="structure", headers=None):
    return client.post("/v1/ingest", files={"file": (name, content)}, data={"strategy": strategy}, headers=headers)


def test_an_uploaded_document_is_indexed_and_can_be_asked_about(data):
    client, _, embed = make(data)
    reply = upload(client, "space.md", b"# Moons\n\nJupiter has ninety five known moons.\n")
    body = reply.json()
    assert reply.status_code == 200 and body["status"] == "loaded" and body["records"] >= 1
    assert body["chunks_indexed"] >= 2 and body["embeddings_sent"] >= 1 and body["strategy"] == "structure"
    listed = {d["source_file"] for d in client.get("/v1/documents").json()["documents"]}
    assert listed == {"guide.md", "space.md"}
    answer = ask(client, "How many moons does Jupiter have?", min_confidence=0.0).json()
    assert any(s["source_file"] == "space.md" for s in answer["sources"])
    assert embed.sent >= body["embeddings_sent"]


def test_uploading_the_same_file_again_changes_nothing(data):
    client, _, embed = make(data)
    content = b"# Moons\n\nJupiter has ninety five known moons.\n"
    assert upload(client, "space.md", content).json()["status"] == "loaded"
    sent = embed.sent
    again = upload(client, "space.md", content).json()
    assert again["status"] == "duplicate" and again["embeddings_sent"] == 0 and embed.sent == sent
    assert len(client.get("/v1/documents").json()["documents"]) == 2


def test_a_changed_file_with_the_same_name_replaces_the_old_version(data):
    client, _, _ = make(data)
    upload(client, "space.md", b"# Moons\n\nJupiter has ninety five known moons.\n")
    reply = upload(client, "space.md", b"# Moons\n\nSaturn has more moons than Jupiter.\n").json()
    assert reply["replaced"] == 1
    documents = client.get("/v1/documents").json()["documents"]
    assert sorted(d["source_file"] for d in documents) == ["guide.md", "space.md"]
    answer = ask(client, "Which planet has more moons?", min_confidence=0.0).json()
    texts = " ".join(s["text"] for s in answer["sources"])
    assert "Saturn" in texts and "ninety five" not in texts


def test_a_failed_ingest_puts_everything_back_as_it_was(data):
    client, service, embed = make(data)
    before = json.dumps(client.get("/v1/documents").json(), sort_keys=True)
    raw_before = sorted(p.name for p in (data / "raw").rglob("*"))
    embed.fail = True
    reply = upload(client, "space.md", b"# Moons\n\nJupiter has ninety five known moons.\n")
    assert reply.status_code == 503 and "daily limit" in reply.json()["error"]["message"]
    embed.fail = False
    assert json.dumps(client.get("/v1/documents").json(), sort_keys=True) == before
    assert sorted(p.name for p in (data / "raw").rglob("*")) == raw_before
    assert ask(client).json()["answered"]  # and questions still work


def test_unusable_uploads_are_refused_without_changing_anything(data):
    client, _, _ = make(data)
    assert upload(client, "image.png", b"\x89PNG").status_code == 415
    assert upload(client, "empty.txt", b"   \n").status_code == 422
    assert upload(client, ".hidden.md", b"# x\n\ntext here").status_code == 422
    assert upload(client, "broken.pdf", b"this is not a pdf").status_code == 422
    assert upload(client, "a.md", b"# A\n\ntext", strategy="semantic").status_code == 400
    assert upload(client, "a.md", b"# A\n\ntext", strategy="nope").status_code == 422
    assert [d["source_file"] for d in client.get("/v1/documents").json()["documents"]] == ["guide.md"]


def test_a_file_over_the_size_limit_is_refused(data):
    service = Service(data, embedder=FakeEmbedder(), reranker=FakeReranker(), chat=FakeChat(), max_upload_bytes=100)
    client = TestClient(create_app(service, api_token="", rate_limit=0))
    reply = upload(client, "big.md", b"# Big\n\n" + b"word " * 100)
    assert reply.status_code == 413 and reply.json()["error"]["code"] == "file_too_large"


def test_ingest_needs_the_token_when_one_is_set_and_questions_do_not(data):
    client, _, _ = make(data, api_token="secret")
    content = b"# Moons\n\nJupiter has ninety five known moons.\n"
    assert upload(client, "space.md", content).status_code == 401
    assert upload(client, "space.md", content, headers={"X-API-Key": "wrong"}).status_code == 401
    assert upload(client, "space.md", content, headers={"X-API-Key": "secret"}).status_code == 200
    assert ask(client).status_code == 200 and client.get("/v1/documents").status_code == 200


def test_questions_are_turned_away_while_a_document_is_being_added(data):
    client, service, _ = make(data)
    started, release = threading.Event(), threading.Event()
    original = service._embed.__call__

    class Slow(FakeEmbedder):
        def __call__(self, texts):
            started.set()
            release.wait(5)
            return super().__call__(texts)

    service._embed = Slow()
    result = {}
    worker = threading.Thread(target=lambda: result.update(
        reply=upload(client, "space.md", b"# Moons\n\nJupiter has ninety five known moons.\n")))
    worker.start()
    assert started.wait(5)
    busy = ask(client)
    assert busy.status_code == 503 and busy.json()["error"]["code"] == "indexing_in_progress"
    assert busy.headers["Retry-After"] == "15"
    second = upload(client, "other.md", b"# O\n\nsome other text here")
    assert second.status_code == 409 and second.json()["error"]["code"] == "ingest_in_progress"
    release.set()
    worker.join()
    assert result["reply"].status_code == 200
    assert ask(client).status_code == 200


def test_an_ingest_waits_for_a_running_question_and_gives_up_if_it_never_ends(data, monkeypatch):
    service = Service(data, embedder=FakeEmbedder(), reranker=FakeReranker(), chat=FakeChat())
    monkeypatch.setattr("hybrid_rag.api.service.DRAIN_SECONDS", 0.05)
    with service._reading():
        with pytest.raises(IndexingBusy):
            with service._writer():
                pass
    with service._writer():  # and works once the question is over
        pass


# --- the service as a whole ---


def test_the_service_never_touches_the_network_for_listing_or_health(data, monkeypatch):
    client, _, _ = make(data)

    def no_network(*args, **kwargs):
        raise AssertionError("no network allowed")

    monkeypatch.setattr(socket, "create_connection", no_network)
    assert client.get("/v1/documents").status_code == 200 and client.get("/v1/health").status_code == 200


def test_a_missing_key_gives_a_clear_503_not_a_crash(data):
    service = Service(data)  # the real services, but no key anywhere
    client = TestClient(create_app(service, api_token="", rate_limit=0))
    reply = ask(client)
    assert reply.status_code == 503 and "OPENROUTER_API_KEY" in reply.json()["error"]["message"]


def test_the_openapi_document_describes_every_route_and_error():
    document = create_app(Service(Path("nowhere")), api_token="", rate_limit=0).openapi()
    assert set(document["paths"]) == {"/v1/ask", "/v1/search", "/v1/documents", "/v1/ingest", "/v1/health"}
    assert document["info"]["title"] == "Hybrid RAG API"
    ask_route = document["paths"]["/v1/ask"]["post"]
    assert {"200", "422", "429", "503"} <= set(ask_route["responses"])
    assert "X-API-Key" in json.dumps(document["components"]["securitySchemes"])
    assert "AskRequest" in document["components"]["schemas"]


# --- every key used up, and the settings ---


class UsedUpChat(FakeChat):
    """Every request fails as if the free requests were gone, and says when they come back."""

    def __init__(self, exhausted):
        super().__init__()
        from types import SimpleNamespace

        soon = (__import__("time").time() + 3600) * 1000
        self.ring = SimpleNamespace(exhausted={0} if exhausted else set(), clients=[object()], resets=[soon])

    def __call__(self, messages):
        from hybrid_rag.llm import ChatError

        raise ChatError("every key has used its daily limit")


def test_when_every_key_is_used_up_the_answer_is_a_503_that_says_when_to_retry(data):
    client, _, _ = make(data, chat=UsedUpChat(exhausted=True))
    reply = ask(client, min_confidence=0.0)
    error = reply.json()["error"]
    assert reply.status_code == 503 and error["code"] == "service_unavailable"
    assert "daily limit" in error["message"] and 3500 <= int(reply.headers["Retry-After"]) <= 3600
    assert error["detail"]["reason"] == "unavailable" and error["detail"]["passages"]  # what was found is not lost


def test_a_temporary_failure_is_still_a_refusal_with_the_closest_passages(data):
    client, _, _ = make(data, chat=UsedUpChat(exhausted=False))
    reply = ask(client, min_confidence=0.0)
    body = reply.json()
    assert reply.status_code == 200 and not body["answered"] and body["refusal"]["reason"] == "unavailable"
    assert body["refusal"]["passages"]


def test_empty_settings_mean_the_defaults_and_a_bad_number_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "")
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "")
    monkeypatch.setenv("API_TOKEN", "")
    from hybrid_rag.api.app import data_dir_setting, rate_limit_setting

    assert data_dir_setting() == Path("data") and rate_limit_setting() == 20
    assert create_app().openapi()["info"]["title"] == "Hybrid RAG API"
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "often")
    with pytest.raises(ValueError, match="API_RATE_LIMIT_PER_MINUTE must be a whole number"):
        rate_limit_setting()
    monkeypatch.setenv("API_RATE_LIMIT_PER_MINUTE", "5")
    monkeypatch.setenv("DATA_DIR", "somewhere")
    assert rate_limit_setting() == 5 and data_dir_setting() == Path("somewhere")


def test_a_question_does_not_block_an_ingest_while_the_judge_is_running(data):
    """The judge only reads the answer, so the index is free as soon as the answer is written."""
    client, service, _ = make(data)
    seen = {}

    class Probe(FakeChat):
        def __call__(self, messages):
            if "Reply with only a JSON object" in messages[0]["content"]:
                seen["readers"] = service._readers
            return super().__call__(messages)

    service._chat = Probe()
    assert ask(client).status_code == 200 and seen["readers"] == 0


# --- comparing the searches (no answer is written) ---


def search(client, question="What is the pool answer?", **extra):
    return client.post("/v1/search", json={"question": question, **extra})


def test_search_returns_each_mode_with_candidates_before_and_final_chunks_after_reranking(data):
    chat = FakeChat()
    client, _, embed = make(data, chat=chat)
    reply = search(client)
    body = reply.json()
    assert reply.status_code == 200 and [r["mode"] for r in body["results"]] == ["hybrid", "dense", "keyword"]
    hybrid = body["results"][0]
    assert hybrid["candidates"][0]["rank"] == 1 and hybrid["candidates"][0]["reranked_rank"] >= 1
    assert hybrid["final"][0]["number"] == 1 and "pool answer is yes" in hybrid["final"][0]["text"]
    assert hybrid["score_kind"].startswith("fused") and body["results"][1]["score_kind"] == "cosine similarity"
    assert chat.requests == 0 and body["usage"]["free_requests"] == 0  # retrieval only
    assert body["usage"]["rerank_calls"] == 1  # one reranker call scores every chunk any mode found
    assert body["usage"]["embeddings_sent"] == 1


def test_hybrid_candidates_say_where_each_chunk_was_found(data):
    client, _, _ = make(data)
    candidate = search(client).json()["results"][0]["candidates"][0]
    assert candidate["dense_rank"] is not None or candidate["keyword_rank"] is not None
    dense_only = search(client, modes=["dense"]).json()["results"][0]["candidates"][0]
    assert dense_only["dense_rank"] is None and dense_only["keyword_rank"] is None


def test_keyword_search_alone_needs_no_embedding(data):
    client, _, embed = make(data)
    body = search(client, modes=["keyword"]).json()
    assert body["usage"]["embeddings_sent"] == 0 and embed.sent == 0
    assert [r["mode"] for r in body["results"]] == ["keyword"] and body["same_final"] is True


def test_search_says_whether_each_mode_would_refuse_and_whether_the_final_chunks_match(data):
    client, _, _ = make(data)
    refused = search(client, "What is a transformer attention mechanism?").json()
    assert all(r["would_refuse"] for r in refused["results"]) and refused["threshold"] == 0.38
    answered = search(client, min_confidence=0.0).json()
    assert not any(r["would_refuse"] for r in answered["results"])
    assert isinstance(answered["same_final"], bool)


def test_search_rejects_bad_requests_like_ask_does(data):
    client, _, _ = make(data)
    for body in ({"question": ""}, {"question": "hi", "modes": []}, {"question": "hi", "modes": ["fuzzy"]},
                 {"question": "hi", "strategy": "nope"}):
        assert client.post("/v1/search", json=body).status_code == 422
    assert search(client, strategy="fixed").status_code == 503  # not built


def test_search_counts_against_the_same_rate_limit(data):
    client, _, _ = make(data, rate_limit=1)
    assert search(client).status_code == 200 and search(client).status_code == 429


# --- a public service: questions need the token too, and it refuses to run open ---


def test_protected_questions_need_the_token_but_health_stays_open(data):
    client, _, _ = make(data, api_token="secret", protect_questions=True)
    for reply in (ask(client), search(client), client.get("/v1/documents")):
        assert reply.status_code == 401 and reply.json()["error"]["code"] == "unauthorized"
    wrong = {"X-API-Key": "nope"}
    assert client.post("/v1/ask", json={"question": "x"}, headers=wrong).status_code == 401
    good = {"X-API-Key": "secret"}
    assert client.post("/v1/ask", json={"question": "What is the pool answer?"}, headers=good).status_code == 200
    assert client.post("/v1/search", json={"question": "pool"}, headers=good).status_code == 200
    assert client.get("/v1/documents", headers=good).status_code == 200
    assert client.get("/v1/health").status_code == 200  # Render's checks and the dashboard's wake-up need it open


def test_a_stranger_cannot_use_up_the_rate_limit_of_a_legitimate_client(data):
    client, _, _ = make(data, api_token="secret", protect_questions=True, rate_limit=2)
    for _ in range(5):
        assert ask(client).status_code == 401  # turned away before the limit counts them
    good = {"X-API-Key": "secret"}
    assert client.post("/v1/ask", json={"question": "What is the pool answer?"}, headers=good).status_code == 200


def test_the_service_refuses_to_start_public_without_a_token(data, monkeypatch):
    service = Service(data, embedder=FakeEmbedder(), reranker=FakeReranker(), chat=FakeChat())
    with pytest.raises(ValueError, match="API_TOKEN is not set"):
        create_app(service, api_token="", rate_limit=0, protect_questions=True)
    monkeypatch.setenv("RENDER", "true")  # Render sets this on its own services
    with pytest.raises(ValueError, match="API_TOKEN is not set"):
        create_app(service, api_token="", rate_limit=0)
    assert create_app(service, api_token="secret", rate_limit=0).openapi()  # fine once a token is set


def test_protection_is_read_from_the_settings_and_is_always_on_render(data, monkeypatch):
    from hybrid_rag.api.app import protect_setting

    assert protect_setting() is False
    monkeypatch.setenv("API_PROTECT_QUESTIONS", "true")
    assert protect_setting() is True
    monkeypatch.setenv("API_PROTECT_QUESTIONS", "")
    monkeypatch.setenv("RENDER", "true")
    assert protect_setting() is True
    service = Service(data, embedder=FakeEmbedder(), reranker=FakeReranker(), chat=FakeChat())
    client = TestClient(create_app(service, api_token="secret", rate_limit=0))
    assert ask(client).status_code == 401  # on Render the token is needed without any other setting


def test_unprotected_local_use_is_unchanged(data):
    client, _, _ = make(data, api_token="secret")  # a token only for uploads, as before
    assert ask(client).status_code == 200 and client.get("/v1/documents").status_code == 200

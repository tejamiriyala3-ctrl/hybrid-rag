"""Step 17: the dashboard's client, text helpers, HTML pieces and the page itself. No network."""

import json
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from hybrid_rag.dashboard import components as ui
from hybrid_rag.dashboard.client import ApiClient, ApiProblem, Unreachable, Waking
from hybrid_rag.dashboard.text import esc, inline_code, link_citations, shorten, topic_title, where

APP = str(Path(__file__).resolve().parent.parent / "src" / "hybrid_rag" / "dashboard" / "app.py")

# --- turning [1] into links ---


@pytest.mark.parametrize(("text", "expected"), [
    ("It is five seconds [1].", "It is five seconds [1](#source-1)."),
    ("Both [1][3] agree.", "Both [1](#source-1)[3](#source-3) agree."),
    ("Several [2, 3] say so.", "Several [2](#source-2) [3](#source-3) say so."),
    ("Odd [9] and [0] stay.", "Odd [9] and [0] stay."),
    ("A group with one bad number [1, 9] stays whole.", "A group with one bad number [1, 9] stays whole."),
    ("Use `r.history[1]` and `items[2]` [2].", "Use `r.history[1]` and `items[2]` [2](#source-2)."),
    ("Example:\n```python\nx = data[1]\n```\nDone [4].", "Example:\n```python\nx = data[1]\n```\nDone [4](#source-4)."),
    ("A list like [a] or [1-3] is not read.", "A list like [a] or [1-3] is not read."),
    ("No citations here.", "No citations here."),
])
def test_citations_become_links_only_where_they_match_a_source_and_not_in_code(text, expected):
    assert link_citations(text, 5) == expected


def test_no_source_means_no_links():
    assert link_citations("Claim [1].", 0) == "Claim [1]."


def test_helpers_escape_shorten_and_label():
    assert esc('<script>alert("x")</script> & more') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; more"
    assert esc(None) == "" and esc(3) == "3"
    assert shorten("a  b\n c", 20) == "a b c" and shorten("x" * 50, 10) == "x" * 9 + "..."
    assert where("a.pdf", "Intro", 3) == "a.pdf | Intro | p. 3" and where("a.md", None, None) == "a.md"
    assert inline_code("use `follow_redirects` now") == "use <code>follow_redirects</code> now"


# --- the HTML pieces never let document text run ---

HOSTILE = '<img src=x onerror=alert(1)><script>steal()</script>'


def source(**changes):
    base = {"number": 2, "chunk_id": "d:structure:1", "source_file": "n<b>.pdf", "heading_path": "H <i>x</i>",
            "page_number": 4, "text": HOSTILE, "relevance": 0.71, "cited": True}
    return {**base, **changes}


def test_a_source_card_shows_hostile_text_as_text_and_has_the_anchor_the_links_point_to():
    card = ui.source_card(source())
    assert 'id="source-2"' in card and "cited" in card and "page 4" in card
    assert "<script>" not in card and "<img" not in card and "&lt;script&gt;" in card
    assert "<b>" not in card and "<i>" not in card


def test_a_low_relevance_bar_is_marked_and_the_width_is_never_zero():
    assert 'class="bar low"' in ui.source_card(source(relevance=0.1))
    assert "--w:2%" in ui.source_card(source(relevance=0.0))


def test_a_ring_shows_the_score_and_an_unknown_score_is_a_dashed_empty_ring_not_zero():
    full = ui.ring(0.83, "Coverage", 1)
    assert ">83<" in full and "stroke-dashoffset" not in full and "--off:" in full
    unknown = ui.ring(None, "Coverage")
    assert "n/a" in unknown and "unknown" in unknown and 'class="arc"' not in unknown
    assert "--off:0.00" in ui.ring(1.0, "x") and ">0<" in ui.ring(-3.0, "x")  # out-of-range values are clamped


def test_the_weakest_part_is_named_and_a_declined_answer_has_no_total():
    card = ui.confidence_card({"total": 0.7, "retrieval": 0.9, "coverage": 0.4, "completeness": 0.8, "weakest": "coverage",
                               "incomplete": False, "details": {"coverage": "2 of 5 claims verified"}, "notes": ["note <b>"]})
    assert card.count(">weakest<") == 1 and "2 of 5 claims verified" in card and "&lt;b&gt;" in card
    declined = ui.confidence_card({"total": None, "retrieval": 0.1, "coverage": None, "completeness": None,
                                   "weakest": None, "incomplete": True, "details": {}, "notes": []})
    assert "No total" in declined and declined.count('class="ring unknown') == 3


def test_a_claim_shows_its_status_and_the_judges_reason_escaped():
    row = ui.claim_row({"claim": "Uses `x` <b>", "status": "warning", "cited": [1],
                        "sources": [{"source": 1, "verdict": "partial", "reason": "only <i>part</i>"}]})
    assert "partly supported" in row and "<code>x</code>" in row and "&lt;b&gt;" in row and "&lt;i&gt;" in row


def test_a_refusal_lists_the_closest_passages_missing_words_and_documents():
    card = ui.refusal_card({
        "reason": "low_retrieval", "detail": "0.02 is below 0.38", "relevance": 0.02, "threshold": 0.38,
        "passages": [{"source_file": "a.pdf", "heading_path": None, "page_number": 3, "relevance": 0.02, "excerpt": HOSTILE}],
        "missing_terms": ["attention"], "documents": [{"source_file": "a.pdf", "relevance": 0.02, "headings": []}],
    })
    assert "do not seem to cover this" in card and "attention" in card and "p. 3" in card and "<script>" not in card


def test_the_run_trace_says_what_really_happened():
    base = {"search": "hybrid", "strategy": "structure", "answered": True, "sources": [{"relevance": 0.8}],
            "models": {"answer": "nvidia/nemotron:free", "judge": None, "skipped": []},
            "usage": {"rerank_cost_usd": 0.0001}, "verification": {"judge_model": "google/gemma:free"},
            "confidence": {"total": 0.77}}
    trace = ui.trace_strip(base)
    assert "nemotron" in trace and "by gemma" in trace and "confidence 0.77" in trace and trace.count("stage done") == 5
    refused = ui.trace_strip({**base, "answered": False, "verification": None, "confidence": {"total": None}})
    assert "not written" in refused and refused.count("stage skip") == 3


def test_the_comparison_marks_chunks_only_one_search_found_and_how_reranking_moved_them():
    result = {"mode": "dense", "score_kind": "cosine similarity", "best_relevance": 0.5, "would_refuse": False,
              "candidates": [{"rank": 1, "reranked_rank": 3, "chunk_id": "a", "source_file": "f", "page_number": 1,
                              "score": 0.9, "excerpt": "x", "dense_rank": 1, "keyword_rank": None},
                             {"rank": 2, "reranked_rank": 1, "chunk_id": "b", "source_file": "f", "page_number": 2,
                              "score": 0.8, "excerpt": "y", "dense_rank": 2, "keyword_rank": None}],
              "final": [{"number": 1, "chunk_id": "b", "source_file": "f", "page_number": 2, "text": "y",
                         "relevance": 0.7, "before_rank": 2}]}
    before = ui.compare_column(result, "before", {"b"})
    assert before.count("only here") == 1 and "to #3 after reranking" in before and "to #1 after reranking" in before
    after = ui.compare_column(result, "after", {"b"})
    assert "only here" not in after and "was #2 before reranking" in after


def test_the_waiting_card_shows_the_time_and_the_hero_lists_the_steps():
    assert "03.5s" in ui.waiting(3.5, "slow <models>") and "&lt;models&gt;" in ui.waiting(3.5, "slow <models>")
    assert ui.hero([("01", "Retrieve", "finds")]).count('class="card"') == 1


# --- the client ---


def client_with(handler):
    return ApiClient("http://api.test", httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handler)))


def test_the_client_sends_the_question_and_options_and_returns_the_json():
    seen = {}

    def handler(request):
        seen["url"], seen["body"] = str(request.url), json.loads(request.content)
        return httpx.Response(200, json={"answered": True})

    reply = client_with(handler).ask("why?", "fixed", "dense", False, 0.5)
    assert reply == {"answered": True} and seen["url"] == "http://api.test/v1/ask"
    assert seen["body"] == {"question": "why?", "strategy": "fixed", "search": "dense", "verify": False, "min_confidence": 0.5}
    client_with(handler).ask("why?", "fixed", "dense", True, None)
    assert "min_confidence" not in seen["body"]


def test_the_search_call_names_the_modes():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={})

    client_with(handler).search("q", "structure", ["hybrid", "dense"], None)
    assert seen["body"] == {"question": "q", "strategy": "structure", "modes": ["hybrid", "dense"]}


def test_an_error_from_the_service_keeps_its_code_message_and_retry_time():
    def handler(request):
        return httpx.Response(503, headers={"Retry-After": "120"}, json={"error": {
            "code": "service_unavailable", "message": "every key is used up", "detail": {"passages": []}}})

    with pytest.raises(ApiProblem) as error:
        client_with(handler).ask("q", "structure", "hybrid", True, None)
    assert (error.value.status, error.value.code, error.value.retry_after) == (503, "service_unavailable", 120)
    assert error.value.message == "every key is used up" and error.value.detail == {"passages": []}


def test_an_unreadable_error_reply_still_becomes_a_clear_problem():
    with pytest.raises(ApiProblem) as error:
        client_with(lambda request: httpx.Response(500, text="Internal Server Error")).health()
    assert error.value.status == 500 and error.value.code == "http_error"


def test_the_hosts_own_502_503_504_pages_mean_the_service_is_waking_not_broken():
    for status in (502, 503, 504):
        with pytest.raises(Waking, match=str(status)):
            client_with(lambda request, status=status: httpx.Response(status, text="no-server")).health()
    # the service's own JSON 503 is a real error, not a sleeping service
    own = httpx.Response(503, json={"error": {"code": "index_not_ready", "message": "x", "detail": None}})
    with pytest.raises(ApiProblem) as error:
        client_with(lambda request: own).health()
    assert error.value.code == "index_not_ready"


def test_a_health_check_that_times_out_is_a_service_waking_but_a_slow_question_is_just_slow():
    def slow(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(Waking):
        client_with(slow).health()
    with pytest.raises(ApiProblem) as error:
        client_with(slow).ask("q", "structure", "hybrid", True, None)
    assert error.value.code == "timeout"


def test_the_client_sends_the_token_with_every_request():
    seen = []

    def handler(request):
        seen.append(request.headers.get("x-api-key"))
        return httpx.Response(200, json={})

    http = httpx.Client(base_url="http://api.test", transport=httpx.MockTransport(handler), headers={"X-API-Key": "tok"})
    client = ApiClient("http://api.test", http)
    client.health(), client.documents(), client.ask("q", "structure", "hybrid", True, None)
    assert seen == ["tok", "tok", "tok"]
    built = ApiClient("http://api.test", token="abc")
    assert built.http.headers["x-api-key"] == "abc" and "x-api-key" not in ApiClient("http://api.test").http.headers


def test_a_service_that_is_not_running_or_too_slow_is_reported_plainly():
    def refused(request):
        raise httpx.ConnectError("refused")

    def slow(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(Unreachable, match="nothing is answering at http://api.test"):
        client_with(refused).health()
    with pytest.raises(ApiProblem) as error:
        client_with(slow).ask("q", "structure", "hybrid", True, None)
    assert error.value.code == "timeout"


# --- the page, run with a pretend service ---


def sources(count=3):
    return [{"number": n, "chunk_id": f"c{n}", "source_file": "notes.pdf", "heading_path": None, "page_number": n,
             "text": f"Passage {n} says <b>things</b>.", "relevance": 0.9 - n / 10, "cited": n <= 2} for n in range(1, count + 1)]


def reply(answered=True, **changes):
    base = {
        "question": "Why?", "answered": answered, "answer": "Because of noise [1] and flexibility [2] and `code` [9]." if answered else None,
        "refusal": None if answered else {"reason": "low_retrieval", "detail": "0.02 is below the minimum 0.38",
                                          "relevance": 0.02, "threshold": 0.38, "missing_terms": ["attention"],
                                          "passages": [{"source_file": "notes.pdf", "heading_path": None, "page_number": 3,
                                                        "relevance": 0.02, "excerpt": "closest text"}], "documents": []},
        "sources": sources(), "cited": [1, 2] if answered else [], "invalid_citations": [9] if answered else [],
        "verification": {"judge_model": "j/m:free", "counts": {"verified": 2, "warning": 0, "unsupported": 0, "uncited": 0, "unjudged": 0},
                         "claims": [{"claim": "Because of noise.", "status": "verified", "cited": [1],
                                     "sources": [{"source": 1, "verdict": "supported", "reason": "yes"}]}],
                         "parts": [{"text": "why", "status": "addressed"}], "error": None, "note": None} if answered else None,
        "confidence": {"total": 0.81 if answered else None, "retrieval": 0.8, "coverage": 1.0 if answered else None,
                       "completeness": 1.0 if answered else None, "weakest": "retrieval" if answered else None,
                       "incomplete": False, "details": {}, "notes": []},
        "models": {"answer": "w/m:free", "judge": "j/m:free", "skipped": []},
        "usage": {"free_requests": 2, "rerank_calls": 1, "rerank_cost_usd": 0.0001, "embeddings_sent": 0, "embeddings_reused": 1},
        "strategy": "structure", "search": "hybrid", "warnings": [], "elapsed_seconds": 1.5,
    }
    return {**base, **changes}


def comparison():
    def mode(name, ids):
        return {"mode": name, "score_kind": "kind", "best_relevance": 0.8, "would_refuse": False,
                "candidates": [{"rank": n, "reranked_rank": n, "chunk_id": c, "source_file": "notes.pdf", "page_number": n,
                                "score": 0.5, "excerpt": "ex", "dense_rank": None, "keyword_rank": None}
                               for n, c in enumerate(ids, 1)],
                "final": [{"number": n, "chunk_id": c, "source_file": "notes.pdf", "page_number": n, "text": "t",
                           "relevance": 0.7, "before_rank": n} for n, c in enumerate(ids, 1)]}
    return {"question": "Why?", "strategy": "structure", "threshold": 0.38, "same_final": False,
            "results": [mode("hybrid", ["c1", "c2"]), mode("dense", ["c1", "c3"]), mode("keyword", ["c9"])],
            "usage": {"free_requests": 0, "rerank_calls": 1, "rerank_cost_usd": 0.0001, "embeddings_sent": 0, "embeddings_reused": 1},
            "warnings": [], "elapsed_seconds": 0.4}


class Fake:
    """Replaces the client's methods, and remembers how it was called."""

    def __init__(self, monkeypatch, ask=None, search=None, health=None):
        self.asked, self.searched = [], []
        self.ask_reply = ask if ask is not None else reply()
        self.search_reply = search if search is not None else comparison()
        monkeypatch.setattr(ApiClient, "health", lambda c: health or {
            "status": "ok", "ready": True, "api_keys": 2,
            "strategies": {"fixed": {"indexed": True}, "structure": {"indexed": True}, "semantic": {"indexed": False}}})
        monkeypatch.setattr(ApiClient, "documents", lambda c: {"documents": [
            {"source_file": "notes.pdf", "records": 91, "chunks": {}, "missing_from": []}]})

        def do_ask(c, *args):
            self.asked.append(args)
            if isinstance(self.ask_reply, Exception):
                raise self.ask_reply
            return self.ask_reply

        def do_search(c, *args):
            self.searched.append(args)
            if isinstance(self.search_reply, Exception):
                raise self.search_reply
            return self.search_reply

        monkeypatch.setattr(ApiClient, "ask", do_ask)
        monkeypatch.setattr(ApiClient, "search", do_search)


def page(url="http://api.test"):
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["api_url"] = url
    return app


def type_and_ask(app, text):
    app.text_input(key="question").set_value(text)
    app.button[0].click() if False else None
    submit = next(b for b in app.button if getattr(b, "label", "") == "Ask")
    submit.click()
    return app.run()


def markdown_text(app):
    return "\n".join(m.value for m in app.markdown)


def test_the_empty_page_explains_how_an_answer_is_made(monkeypatch):
    Fake(monkeypatch)
    app = page().run()
    assert not app.exception
    text = markdown_text(app)
    assert "Ask the documents anything" in text and "service online" in text and "2 of 3 indexes ready" in text


def test_asking_shows_the_answer_with_working_citation_links_sources_and_confidence(monkeypatch):
    fake = Fake(monkeypatch)
    app = type_and_ask(page().run(), "Why does it happen?")
    assert not app.exception
    text = markdown_text(app)
    assert "Because of noise [1](#source-1) and flexibility [2](#source-2) and `code` [9]." in text  # 9 matches no source
    assert 'id="source-1"' in text and 'id="source-3"' in text and "Passage 1 says &lt;b&gt;things&lt;/b&gt;." in text
    assert "<b>things</b>" not in text  # passage text is escaped
    assert "81" in text and "cites numbers that match no source" in text
    assert fake.asked == [("Why does it happen?", "structure", "hybrid", True, None)]
    assert fake.searched and fake.searched[0][2] == ["hybrid", "dense", "keyword"]  # the free comparison ran too


def test_the_sidebar_settings_reach_the_service(monkeypatch):
    fake = Fake(monkeypatch)
    app = page().run()
    app.toggle(key="verify").set_value(False)
    app.toggle(key="custom_threshold").set_value(True)
    app.toggle(key="compare_auto").set_value(False)
    app = app.run()
    app.slider(key="threshold").set_value(0.6)
    app = type_and_ask(app, "q")
    assert fake.asked == [("q", "structure", "hybrid", False, 0.6)] and fake.searched == []


def test_an_example_button_asks_that_question_at_once(monkeypatch):
    fake = Fake(monkeypatch)
    app = page().run()
    next(b for b in app.button if b.key == "example-1").click()
    app = app.run()
    assert fake.asked and fake.asked[0][0] == "Why does overfitting happen?" and not app.exception


def test_a_refusal_shows_what_was_found_instead_of_an_answer(monkeypatch):
    Fake(monkeypatch, ask=reply(answered=False))
    app = type_and_ask(page().run(), "What is attention?")
    text = markdown_text(app)
    assert "do not seem to cover this" in text and "attention" in text and "closest text" in text
    assert "No total: no answer was written." in text and 'class="card answer"' not in text


def test_an_error_from_the_service_is_a_card_with_what_to_do(monkeypatch):
    Fake(monkeypatch, ask=ApiProblem(503, "service_unavailable", "every key is used up", None, 120))
    app = type_and_ask(page().run(), "q")
    text = markdown_text(app)
    assert not app.exception and "Service unavailable" in text and "every key is used up" in text
    assert "05:30 IST" in text and "about 120 seconds" in text


def test_a_failed_comparison_does_not_lose_the_answer(monkeypatch):
    Fake(monkeypatch, search=ApiProblem(503, "service_unavailable", "down"))
    app = type_and_ask(page().run(), "q")
    text = markdown_text(app)
    assert not app.exception and "Because of noise" in text
    app.segmented_control(key="section-1").set_value("Compare searches")
    app = app.run()
    assert any(b.label.startswith("Run the comparison") for b in app.button)


def test_the_page_says_so_when_the_service_is_offline_and_does_not_ask(monkeypatch):
    fake = Fake(monkeypatch)
    monkeypatch.setattr(ApiClient, "health", lambda c: (_ for _ in ()).throw(Unreachable("nothing is answering at http://api.test")))
    app = type_and_ask(page().run(), "q")
    text = markdown_text(app)
    assert "service offline" in text and text.count("The service is not running") == 1 and "09a_api_start.sh" in text
    assert fake.asked == []


def test_earlier_questions_are_kept_and_can_be_shown_again(monkeypatch):
    fake = Fake(monkeypatch)
    app = type_and_ask(page().run(), "first question")
    fake.ask_reply = reply(answer="Second answer [1].", cited=[1], invalid_citations=[])
    app = type_and_ask(app, "second question")
    assert "Second answer" in markdown_text(app)
    next(b for b in app.button if b.key == "history-1").click()
    app = app.run()
    assert "Because of noise" in markdown_text(app) and len(fake.asked) == 2  # no new request


def test_the_query_parameter_asks_once(monkeypatch):
    fake = Fake(monkeypatch)
    app = page()
    app.query_params["q"] = "from the address bar"
    app.run()
    assert [a[0] for a in fake.asked] == ["from the address bar"]
    app.run()
    assert len(fake.asked) == 1  # not again on the next interaction


def test_a_warning_from_the_service_is_shown(monkeypatch):
    Fake(monkeypatch, ask=reply(warnings=["the 'fixed' index does not include 1 loaded document(s)"]))
    app = type_and_ask(page().run(), "q")
    assert "does not include 1 loaded document" in markdown_text(app)


def open_section(app, name, entry=1):
    app.segmented_control(key=f"section-{entry}").set_value(name)
    return app.run()


def test_the_compare_section_shows_each_search_and_keeps_you_there_when_the_view_changes(monkeypatch):
    Fake(monkeypatch)
    app = open_section(type_and_ask(page().run(), "q"), "Compare searches")
    text = markdown_text(app)
    assert "kind" in text  # each column says what its scores mean
    assert text.count("only here") >= 2  # c2 only in hybrid, c3 only in dense
    assert "Highlighted chunks appear in only one search" in text
    app.segmented_control(key="view-1").set_value("After reranking")
    app = app.run()
    assert not app.exception and app.segmented_control(key="section-1").value == "Compare searches"
    assert "give the answer model different chunks" in markdown_text(app)


def test_identical_final_chunks_are_said_to_be_identical(monkeypatch):
    same = comparison()
    for result in same["results"]:
        result["candidates"], result["final"] = same["results"][0]["candidates"], same["results"][0]["final"]
    Fake(monkeypatch, search=same)
    app = open_section(type_and_ask(page().run(), "q"), "Compare searches")
    app.segmented_control(key="view-1").set_value("After reranking")
    assert "exactly the same five chunks" in markdown_text(app.run())


def test_one_selected_search_highlights_nothing(monkeypatch):
    Fake(monkeypatch)
    app = open_section(type_and_ask(page().run(), "q"), "Compare searches")
    app.multiselect(key="modes-1").set_value(["hybrid"])
    assert "only here" not in markdown_text(app.run())


def test_write_both_answers_asks_for_hybrid_and_dense_and_shows_both(monkeypatch):
    fake = Fake(monkeypatch)
    app = open_section(type_and_ask(page().run(), "q"), "Compare searches")
    fake.asked.clear()
    next(b for b in app.button if b.key == "both-1").click()
    app = app.run()
    assert [a[2] for a in fake.asked] == ["hybrid", "dense"] and not app.exception
    assert markdown_text(app).count("Because of noise") >= 2


def test_the_details_sections_show_the_claim_check_and_the_raw_result(monkeypatch):
    Fake(monkeypatch)
    app = type_and_ask(page().run(), "q")
    assert "Claim check by j" in markdown_text(app).replace("</h4>", "") or "Because of noise." in markdown_text(app)
    app = open_section(app, "Run details")
    assert not app.exception and "Because of noise" in json.dumps([j.value for j in app.json])


# --- slow requests survive a rerun of the page ---

import time  # noqa: E402

from hybrid_rag.dashboard.jobs import Job  # noqa: E402


def test_a_job_finishes_in_the_background_even_if_nobody_is_waiting():
    job = Job(lambda: (time.sleep(0.15), "result")[1], lambda error: None)
    assert job.running and job.result is None
    time.sleep(0.4)  # the reader touched something and the page stopped waiting
    assert not job.running and job.result == "result" and job.error is None
    assert job.wait(0) is True


def test_a_job_that_fails_keeps_the_error_for_the_page_to_show():
    def refuse():
        raise ApiProblem(429, "rate_limited", "too many questions", None, 30)

    job = Job(refuse, lambda error: {"title": error.code, "message": error.message})
    assert job.wait(2) and job.error == {"title": "rate_limited", "message": "too many questions"}
    surprise = Job(lambda: 1 / 0, lambda error: None)
    assert surprise.wait(2) and surprise.error["title"] == "Something went wrong" and "division" in surprise.error["message"]


def test_a_page_that_comes_back_while_a_question_is_still_running_waits_for_it_and_shows_it(monkeypatch):
    fake = Fake(monkeypatch)
    started = Job(lambda: (time.sleep(0.6), {"response": reply(), "comparison": comparison()})[1], lambda error: None)
    entry = {"id": 1, "question": "slow one", "options": {"strategy": "structure", "search": "hybrid", "verify": True,
                                                         "min_confidence": None},
             "error": None, "response": None, "comparison": None, "answers": {}, "settled": False, "both": None,
             "job": started}
    app = page()
    app.session_state["history"] = [entry]
    app.session_state["current"] = 1
    app = app.run()
    assert not app.exception and "Because of noise" in markdown_text(app)
    assert fake.asked == []  # the answer came from the job that was already running, not from a new request


def test_a_failed_job_is_shown_as_a_card_when_the_page_comes_back(monkeypatch):
    Fake(monkeypatch)
    failed = Job(lambda: (_ for _ in ()).throw(ApiProblem(503, "service_unavailable", "keys used up")),
                 lambda error: {"title": "Service unavailable", "message": error.message})
    entry = {"id": 1, "question": "q", "options": {"strategy": "structure", "search": "hybrid", "verify": True,
                                                   "min_confidence": None},
             "error": None, "response": None, "comparison": None, "answers": {}, "settled": False, "both": None,
             "job": failed}
    app = page()
    app.session_state["history"], app.session_state["current"] = [entry], 1
    assert "keys used up" in markdown_text(app.run())


def test_the_key_count_is_not_in_the_header(monkeypatch):
    Fake(monkeypatch)
    text = markdown_text(page().run())
    assert "2 keys" not in text and "indexes ready" in text


# --- a public deployment: the password, the token and a service that is asleep ---


def login(app, password):
    app.text_input[0].set_value(password)
    next(b for b in app.button if getattr(b, "label", "") == "Enter").click()
    return app.run()


def test_with_a_password_nothing_is_shown_or_asked_until_it_is_right(monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "open-sesame")
    fake = Fake(monkeypatch)
    app = page().run()
    text = markdown_text(app)
    assert "Enter the access password" in text and "Ask the documents anything" not in text
    assert not any(b.label == "Ask" for b in app.button if hasattr(b, "label"))  # no question box either
    assert "notes.pdf" not in text and fake.asked == []


def test_a_wrong_password_is_refused_and_the_right_one_opens_the_page(monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "open-sesame")
    monkeypatch.setattr("time.sleep", lambda seconds: None)  # the wait after a wrong try is not under test
    Fake(monkeypatch)
    app = login(page().run(), "guess")
    assert "Wrong password" in markdown_text(app) and "Ask the documents anything" not in markdown_text(app)
    app = login(app, "open-sesame")
    assert not app.exception and "Ask the documents anything" in markdown_text(app)
    assert "Enter the access password" not in markdown_text(app.run())  # and it stays open for the session


def test_the_password_check_does_not_trust_a_prefix_or_a_different_case(monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "Open-Sesame")
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    Fake(monkeypatch)
    app = page().run()
    for wrong in ("Open", "open-sesame", "Open-Sesame ", ""):
        app = login(app, wrong)
        assert "Ask the documents anything" not in markdown_text(app)


def test_the_query_parameter_cannot_get_a_question_past_the_password(monkeypatch):
    monkeypatch.setenv("DASHBOARD_PASSWORD", "pw")
    fake = Fake(monkeypatch)
    app = page()
    app.query_params["q"] = "sneaky"
    app.run()
    assert fake.asked == [] and "Enter the access password" in markdown_text(app)


def test_on_render_the_page_will_not_open_without_a_password(monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("DASHBOARD_PASSWORD", raising=False)
    fake = Fake(monkeypatch)
    app = page().run()
    text = markdown_text(app)
    assert "not set up" in text and "DASHBOARD_PASSWORD is not set" in text
    assert "Ask the documents anything" not in text and fake.asked == []


def test_the_token_from_the_settings_is_sent_to_the_service(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "service-token")
    Fake(monkeypatch)
    built = []
    original = ApiClient.__init__

    def spy(self, base_url="x", http=None, token=""):
        built.append(token)
        original(self, base_url, http, token)

    monkeypatch.setattr(ApiClient, "__init__", spy)
    page("http://token-test.invalid").run()
    assert "service-token" in built


def test_a_sleeping_service_is_waited_for_and_the_page_then_opens(monkeypatch):
    monkeypatch.setenv("DASHBOARD_WAKE_STEP", "0")
    calls = []

    def health(client):
        calls.append(1)
        if len(calls) < 3:
            raise Waking("http://api.test is not responding yet (HTTP 503)")
        return {"status": "ok", "ready": True, "api_keys": 1, "strategies": {"structure": {"indexed": True}}}

    Fake(monkeypatch)
    monkeypatch.setattr(ApiClient, "health", health)
    app = page().run()
    assert len(calls) == 3 and not app.exception
    text = markdown_text(app)
    assert "service online" in text and "Ask the documents anything" in text and "Waking up the service" not in text


def test_a_service_that_never_wakes_is_reported_after_the_limit(monkeypatch):
    monkeypatch.setenv("DASHBOARD_WAKE_STEP", "0")
    monkeypatch.setenv("DASHBOARD_WAKE_SECONDS", "0.05")
    Fake(monkeypatch)

    def health(client):
        raise Waking("http://api.test did not answer within 30 seconds")

    monkeypatch.setattr(ApiClient, "health", health)
    text = markdown_text(page().run())
    assert "service offline" in text or "not running" in text
    assert "did not wake up within" in text or "service offline" in text


def test_waking_while_asking_says_to_wait_a_minute_not_to_start_the_service(monkeypatch):
    fake = Fake(monkeypatch, ask=Waking("http://api.test is not responding yet (HTTP 502)"))
    app = type_and_ask(page().run(), "q")
    text = markdown_text(app)
    assert "waking up" in text and "about a minute" in text and "09a_api_start.sh" not in text
    assert len(fake.asked) == 1


def test_a_refused_connection_is_offline_at_once_and_not_waited_for(monkeypatch):
    monkeypatch.setenv("DASHBOARD_WAKE_SECONDS", "100")
    Fake(monkeypatch)
    calls = []

    def health(client):
        calls.append(1)
        raise Unreachable("nothing is answering at http://api.test")

    monkeypatch.setattr(ApiClient, "health", health)
    text = markdown_text(page().run())
    assert len(calls) == 1 and "service offline" in text  # connection refused is not a sleeping service


def test_empty_or_bad_wake_settings_mean_the_defaults_and_do_not_crash_the_page(monkeypatch):
    monkeypatch.setenv("DASHBOARD_WAKE_SECONDS", "")
    monkeypatch.setenv("DASHBOARD_WAKE_STEP", "often")
    Fake(monkeypatch)
    app = page().run()
    assert not app.exception and "Ask the documents anything" in markdown_text(app)


# --- keeping the page light on a slow host ---


def test_a_deployed_dashboard_does_not_watch_its_own_source_files():
    from hybrid_rag.dashboard.__main__ import command

    local = command(8501, "127.0.0.1", False)
    deployed = command(10000, "0.0.0.0", True, production=True)
    assert "--server.fileWatcherType" not in local
    assert deployed[deployed.index("--server.fileWatcherType") + 1] == "none"
    assert deployed[deployed.index("--server.runOnSave") + 1] == "false"


def test_the_document_list_is_asked_for_once_a_minute_not_on_every_click(monkeypatch):
    fake = Fake(monkeypatch)
    calls = []
    original = ApiClient.documents

    def counting(client):
        calls.append(1)
        return original(client)

    monkeypatch.setattr(ApiClient, "documents", counting)
    app = page().run()
    for toggle in ("verify", "custom_threshold", "compare_auto"):
        app.toggle(key=toggle).set_value(not app.toggle(key=toggle).value)
        app = app.run()
    assert len(calls) == 1 and not app.exception and fake.asked == []


def test_the_comparison_can_be_off_by_default_and_the_timer_setting_is_safe(monkeypatch):
    monkeypatch.setenv("DASHBOARD_COMPARE_DEFAULT", "false")
    monkeypatch.setenv("DASHBOARD_TICK", "0")  # too small a value is raised to a safe minimum
    fake = Fake(monkeypatch)
    app = page().run()
    assert app.toggle(key="compare_auto").value is False
    app = type_and_ask(app, "q")
    assert fake.searched == [] and "Because of noise" in markdown_text(app)  # the answer without the comparison
    monkeypatch.setenv("DASHBOARD_COMPARE_DEFAULT", "")
    assert page().run().toggle(key="compare_auto").value is True  # empty means the default, on


# --- "what this demo knows" ---


@pytest.mark.parametrize(("name", "title"), [
    ("09-probability-basics.md", "Probability basics"),
    ("01-learning-algorithms.md", "Learning algorithms"),
    ("docs/guide_to_pools.html", "Guide to pools"),
    ("notes.pdf", "Notes"),
    ("2024.md", "2024"),
    ("---.md", "---.md"),
])
def test_a_file_name_becomes_a_readable_topic(name, title):
    assert topic_title(name) == title


def documents_of(monkeypatch, names):
    monkeypatch.setattr(ApiClient, "documents", lambda c: {"documents": [
        {"source_file": n, "records": 3, "chunks": {}, "missing_from": []} for n in names]})


def test_the_empty_page_lists_what_the_demo_knows(monkeypatch):
    Fake(monkeypatch)
    documents_of(monkeypatch, ["05-overfitting.md", "09-probability-basics.md", "x<b>.md"])
    text = markdown_text(page().run())
    assert "What this demo knows" in text and "Probability basics" in text and "Overfitting" in text
    assert "X&lt;b&gt;" in text and "X<b>" not in text  # file names are escaped too


def test_a_refusal_reminds_the_reader_what_the_documents_cover(monkeypatch):
    Fake(monkeypatch, ask=reply(answered=False))
    documents_of(monkeypatch, ["05-overfitting.md", "06-gradient-descent.md"])
    text = markdown_text(type_and_ask(page().run(), "What is attention?"))
    assert "The documents cover" in text and "Gradient descent" in text


def test_the_topics_box_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("DASHBOARD_SHOW_TOPICS", "false")
    Fake(monkeypatch)
    documents_of(monkeypatch, ["05-overfitting.md"])
    assert "What this demo knows" not in markdown_text(page().run())

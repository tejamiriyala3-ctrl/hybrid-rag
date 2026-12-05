"""The Streamlit page. Start it with:  python -m hybrid_rag.dashboard

It reaches the pipeline only through the web service (API_URL), never by importing it.
"""

import hmac
import json
import os
import time

import streamlit as st

from hybrid_rag.dashboard import components as ui
from hybrid_rag.dashboard.examples import DEFAULT_EXAMPLES
from hybrid_rag.dashboard.client import DEFAULT_URL, ApiClient, ApiProblem, Unreachable, Waking
from hybrid_rag.dashboard.jobs import Job
from hybrid_rag.dashboard.text import esc, link_citations, shorten, topic_title
from hybrid_rag.dashboard.theme import CSS

STRATEGIES = ("structure", "fixed", "semantic")
SEARCHES = ("hybrid", "dense")
HOW = [
    ("01", "Retrieve", "Meaning-based and keyword search find candidate passages, merged by rank."),
    ("02", "Rerank", "A reranker reads each passage with the question and keeps the best five."),
    ("03", "Answer", "A free model writes the answer from those passages only, citing them by number."),
    ("04", "Verify", "A second model checks each claim against the passage it cites and scores confidence."),
]
WAIT_NOTE = "Free models are slow and may be tried one after another. This usually takes 20 to 60 seconds."


def examples() -> list[str]:
    configured = [e.strip() for e in os.environ.get("DASHBOARD_EXAMPLES", "").split(";") if e.strip()]
    return configured or list(DEFAULT_EXAMPLES)


def number_setting(name: str, default: float) -> float:
    """A number from the settings. An empty value (as in .env.example) means the default."""
    value = os.environ.get(name, "").strip()
    try:
        return float(value) if value else default
    except ValueError:
        return default


def flag_setting(name: str, default: bool) -> bool:
    """A yes/no setting. An empty value means the default."""
    value = os.environ.get(name, "").strip().lower()
    return default if not value else value in ("1", "true", "yes", "on")


TICK = max(number_setting("DASHBOARD_TICK", 0.2), 0.05)  # seconds between redraws of the live timer
WAKE_LIMIT = number_setting("DASHBOARD_WAKE_SECONDS", 150)  # how long to wait for a sleeping service
WAKE_STEP = number_setting("DASHBOARD_WAKE_STEP", 3)
PASSWORD = os.environ.get("DASHBOARD_PASSWORD", "").strip()
ON_RENDER = bool(os.environ.get("RENDER"))  # Render sets this on its own services


@st.cache_resource
def client_for(url: str, token: str = "") -> ApiClient:
    return ApiClient(url, token=token)


def make_client(url: str) -> ApiClient:
    return client_for(url, os.environ.get("API_TOKEN", "").strip())


def problem_card(error: dict) -> str:
    return ui.error_card(error["title"], error["message"], error.get("hint", ""))


def describe(error: Exception) -> dict:
    """An error as the page shows it: a title, what happened and what to do."""
    if isinstance(error, Waking):
        return {"title": "The service is waking up", "message": str(error),
                "hint": "Free hosting puts a service to sleep after 15 idle minutes and wakes it on the next visit. "
                        "This takes about a minute: wait a little and ask again."}
    if isinstance(error, Unreachable):
        hint = ("Check the service address under Connection in the sidebar." if ON_RENDER
                else "Start it in another terminal:  ./golden_checks/09a_api_start.sh")
        return {"title": "The service is not running", "message": str(error), "hint": hint}
    wait = f" Try again in about {error.retry_after} seconds." if error.retry_after else ""
    hints = {
        "rate_limited": "Questions are limited per minute because each uses free-model requests.",
        "index_not_ready": "That chunking strategy has not been indexed yet.",
        "indexing_in_progress": "A document is being added to the index.",
        "service_unavailable": "The free requests may be used up for today (the allowance resets at 05:30 IST), or a service is down.",
        "timeout": "The free models were too slow. Ask again, or turn off the claim check in the sidebar.",
    }
    return {"title": error.code.replace("_", " ").capitalize(), "message": error.message,
            "hint": (hints.get(error.code, "") + wait).strip()}


def wake(client: ApiClient) -> dict:
    """Wait for a sleeping service (free hosting wakes it on the first visit, which takes about a minute)."""
    slot = st.empty()
    started = time.monotonic()
    while True:
        slot.markdown(ui.waking(time.monotonic() - started), unsafe_allow_html=True)
        try:
            health = client.health()
            slot.empty()
            return health
        except Waking as error:
            if time.monotonic() - started > WAKE_LIMIT:
                slot.empty()
                return {"offline": f"{error}. It did not wake up within {int(WAKE_LIMIT)} seconds."}
        except (Unreachable, ApiProblem) as error:
            slot.empty()
            return {"offline": str(error)}
        time.sleep(WAKE_STEP)


def read_health(client: ApiClient, force: bool = False) -> dict:
    """The service's health, looked up at most every 10 seconds."""
    state = st.session_state
    if force or "health" not in state or time.monotonic() - state.health_at > 10:
        try:
            state.health = client.health()
        except Waking as error:
            state.health = wake(client) if WAKE_LIMIT > 0 else {"offline": str(error)}
        except (Unreachable, ApiProblem) as error:
            state.health = {"offline": str(error)}
        state.health_at = time.monotonic()
    return state.health


def read_documents(client: ApiClient) -> dict:
    """The document list, asked for at most once a minute: the page reruns on every click, and each
    request to a service on slow hosting costs time."""
    state = st.session_state
    if "documents" not in state or time.monotonic() - state.documents_at > 60:
        state.documents = client.documents()
        state.documents_at = time.monotonic()
    return state.documents


def topic_titles(client: ApiClient) -> list[str]:
    """What the loaded documents are about, for the 'what this demo knows' box. Empty when switched off."""
    if not flag_setting("DASHBOARD_SHOW_TOPICS", True):
        return []
    try:
        titles = [topic_title(d["source_file"]) for d in read_documents(client)["documents"]]
    except (Unreachable, ApiProblem):
        return []
    return titles if 0 < len(titles) <= 40 else []


def locked() -> bool:
    """True (after drawing the login page) when a password is needed and has not been given yet."""
    if ON_RENDER and not PASSWORD:  # a public page must not open without one
        st.markdown(ui.error_card("This dashboard is not set up", "DASHBOARD_PASSWORD is not set.",
                                  "Set it in the service's environment settings and deploy again."), unsafe_allow_html=True)
        return True
    if not PASSWORD or st.session_state.get("authed"):
        return False
    st.markdown('<div style="height:12vh"></div>', unsafe_allow_html=True)
    _, middle, _ = st.columns([1, 1.5, 1])
    with middle:
        st.markdown(ui.login_header(), unsafe_allow_html=True)
        with st.form("login", border=False):
            typed = st.text_input("Access password", type="password", placeholder="Access password",
                                  label_visibility="collapsed")
            entered = st.form_submit_button("Enter", type="primary", use_container_width=True)
        if entered:
            if hmac.compare_digest(typed.encode(), PASSWORD.encode()):
                st.session_state.authed = True
                st.rerun()
            st.session_state.failures = st.session_state.get("failures", 0) + 1
            time.sleep(min(1.5 * st.session_state.failures, 8))  # each wrong try makes the next wait longer
            st.markdown(ui.error_card("Wrong password", "That is not the access password."), unsafe_allow_html=True)
    return True


def ask_and_compare(client: ApiClient, question: str, options: dict, compare: bool) -> dict:
    """Ask the question and, when wanted, run the free search comparison. Runs in a worker thread."""
    response = client.ask(question, options["strategy"], options["search"], options["verify"], options["min_confidence"])
    comparison = None
    if compare:
        try:
            comparison = client.search(question, options["strategy"], ["hybrid", "dense", "keyword"], options["min_confidence"])
        except (ApiProblem, Unreachable):
            comparison = None  # the comparison is a bonus: the answer is not lost if it fails
    return {"response": response, "comparison": comparison}


def start(work) -> Job:
    """Run `work` in the background. It keeps going if the reader touches the page meanwhile."""
    return Job(work, lambda error: describe(error) if isinstance(error, (ApiProblem, Unreachable)) else None)


def wait_for(job: Job, note: str) -> None:
    """Show a live timer until the job is done. A rerun that interrupts this simply waits again."""
    slot = st.empty()
    while not job.wait(TICK):
        slot.markdown(ui.waiting(job.seconds, note), unsafe_allow_html=True)
    slot.empty()


def settle(entry: dict) -> None:
    """Copy a finished job's result into its history entry, once."""
    job = entry["job"]
    if job.running or entry["settled"]:
        return
    entry["settled"] = True
    if job.error:
        entry["error"] = job.error
    else:
        entry["response"], entry["comparison"] = job.result["response"], job.result["comparison"]


# --- page ---

st.set_page_config(page_title="Hybrid RAG", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
state = st.session_state
state.setdefault("history", [])
state.setdefault("current", None)
state.setdefault("pending", None)
state.setdefault("autorun_done", False)
state.setdefault("api_url", os.environ.get("API_URL", "").strip() or DEFAULT_URL)

if locked():  # nothing else is drawn, and no request is made, before the password is right
    st.stop()

client = make_client(state.api_url)
health = read_health(client)
online = "offline" not in health

with st.sidebar:
    st.markdown('<div class="side-label" style="margin-top:.2rem">Retrieval</div>', unsafe_allow_html=True)
    strategy = st.segmented_control("Chunking strategy", STRATEGIES, default="structure", key="strategy") or "structure"
    search = st.segmented_control("Search", SEARCHES, default="hybrid", key="search",
                                  help="hybrid merges meaning-based and keyword search; dense uses meaning-based search only") or "hybrid"
    st.markdown('<div class="side-label">Checks</div>', unsafe_allow_html=True)
    verify = st.toggle("Check every claim", value=True, key="verify",
                       help="A second model checks each claim against its cited passage. Costs one more free-model request.")
    custom = st.toggle("Custom refusal threshold", value=False, key="custom_threshold",
                       help="Below this relevance the answer model is not asked. The server's own value is 0.38 unless changed.")
    min_confidence = st.slider("Minimum relevance", 0.0, 1.0, 0.38, 0.01, key="threshold") if custom else None
    compare_auto = st.toggle("Compare searches after each answer", value=flag_setting("DASHBOARD_COMPARE_DEFAULT", True),
                             key="compare_auto",
                             help="Free: retrieval only, no free-model request.")

    st.markdown('<div class="side-label">Try one</div>', unsafe_allow_html=True)
    for number, example in enumerate(examples()):
        if st.button(example, key=f"example-{number}", use_container_width=True):
            state.pending = example

    if state.history:
        st.markdown('<div class="side-label">Earlier questions</div>', unsafe_allow_html=True)
        for item in state.history[:8]:
            label = shorten(item["question"], 40)
            if st.button(label, key=f"history-{item['id']}", use_container_width=True, help=item["question"]):
                state.current = item["id"]

    st.markdown('<div class="side-label">Documents</div>', unsafe_allow_html=True)
    if online:
        try:
            listing = read_documents(client)
            for doc in listing["documents"]:
                st.markdown(f'<div class="muted" style="font-size:.8rem">{esc(doc["source_file"])} '
                            f'<span class="mono">({doc["records"]})</span></div>', unsafe_allow_html=True)
            if not listing["documents"]:
                st.caption("No documents are loaded.")
        except (Unreachable, ApiProblem):
            st.caption("The document list is not available.")
    with st.expander("Connection"):
        if online:
            st.caption(f'{health.get("api_keys", 0)} API keys configured on the service')
        state.api_url = st.text_input("Service address", value=state.api_url)
        if st.button("Check again", key="recheck"):
            read_health(make_client(state.api_url), force=True)
            st.rerun()

detail = ""
if online:
    ready = [name for name, info in health.get("strategies", {}).items() if info.get("indexed")]
    detail = f"{len(ready)} of 3 indexes ready"
st.markdown(ui.header(online, detail), unsafe_allow_html=True)

with st.form("ask-form", border=False):
    columns = st.columns([7, 1.3])
    typed = columns[0].text_input("Question", placeholder="Ask a question about your documents...",
                                  label_visibility="collapsed", key="question")
    submitted = columns[1].form_submit_button("Ask", type="primary", use_container_width=True)

question = None
shown_problem = False
if submitted and typed.strip():
    question = typed.strip()
elif state.pending:
    question, state.pending = state.pending, None
elif not state.autorun_done and st.query_params.get("q"):
    question = st.query_params["q"].strip()
state.autorun_done = True

if question:
    if not online:
        state.current = None
        shown_problem = True
        st.markdown(problem_card(describe(Unreachable(f"nothing is answering at {state.api_url}"))), unsafe_allow_html=True)
    else:
        options = {"strategy": strategy, "search": search, "verify": verify, "min_confidence": min_confidence}
        entry = {"id": len(state.history) + 1, "question": question, "options": options, "error": None,
                 "response": None, "comparison": None, "answers": {}, "settled": False, "both": None,
                 "job": start(lambda: ask_and_compare(client, question, options, compare_auto))}
        state.history.insert(0, entry)
        state.current = entry["id"]

entry = next((e for e in state.history if e["id"] == state.current), None)

if entry is None:
    if online:
        st.markdown(ui.hero(HOW), unsafe_allow_html=True)
        known = topic_titles(client)
        if known:
            st.markdown(ui.topics_card(known, "What this demo knows",
                                       "Ask about any of these. A question outside them is refused, with the closest passages shown."),
                        unsafe_allow_html=True)
    elif not shown_problem:
        st.markdown(problem_card(describe(Unreachable(health["offline"]))), unsafe_allow_html=True)
    st.stop()

options = entry["options"]
st.markdown(
    f'<div class="chips" style="margin:.4rem 0 1rem">{ui.pill("Q", "info")}'
    f'<span style="font-size:1.12rem;font-weight:600;margin:0 .4rem">{esc(entry["question"])}</span>'
    f'{ui.pill(options["search"])}{ui.pill(options["strategy"])}</div>',
    unsafe_allow_html=True,
)
wait_for(entry["job"], WAIT_NOTE)
settle(entry)
if entry["error"]:
    st.markdown(problem_card(entry["error"]), unsafe_allow_html=True)
    st.stop()

response = entry["response"]
if response["warnings"]:
    st.markdown(ui.warnings_card(response["warnings"]), unsafe_allow_html=True)

left, right = st.columns([1.75, 1], gap="large")
with left:
    if response["answered"]:
        with st.container(key="answer-card"):
            st.markdown('<div style="font-size:.7rem;letter-spacing:.16em;text-transform:uppercase;color:#8E98AD;margin-bottom:.4rem">Answer</div>',
                        unsafe_allow_html=True)
            st.markdown(link_citations(response["answer"], len(response["sources"])))
        invalid = response.get("invalid_citations") or []
        if invalid:
            st.markdown(ui.warnings_card([f"The answer cites numbers that match no source: {invalid}."]), unsafe_allow_html=True)
        if not response["cited"]:
            st.markdown(ui.warnings_card(["The answer cites no source, so it cannot be checked."]), unsafe_allow_html=True)
    else:
        st.markdown(ui.refusal_card(response["refusal"]), unsafe_allow_html=True)
        known = topic_titles(client)
        if known:
            st.markdown(ui.topics_card(known, "The documents cover"), unsafe_allow_html=True)
    st.markdown(ui.footer_chips(response), unsafe_allow_html=True)
    st.markdown(ui.trace_strip(response), unsafe_allow_html=True)
with right:
    st.markdown(ui.confidence_card(response["confidence"]), unsafe_allow_html=True)

st.markdown(f'<div class="section-title">Sources, best first ({len(response["sources"])})</div>', unsafe_allow_html=True)
if response["sources"]:
    st.markdown("".join(ui.source_card(s, i) for i, s in enumerate(response["sources"])), unsafe_allow_html=True)
else:
    st.markdown('<div class="muted">Nothing was retrieved.</div>', unsafe_allow_html=True)

# A selector instead of st.tabs: Streamlit's tabs jump back to the first one whenever a widget inside them changes.
SECTIONS = ("Claim check", "Compare searches", "Run details")
st.markdown('<div style="height:.6rem"></div>', unsafe_allow_html=True)
section = st.segmented_control("Details", SECTIONS, default=SECTIONS[0], key=f"section-{entry['id']}",
                               label_visibility="collapsed") or SECTIONS[0]

if section == "Claim check":
    if response["verification"]:
        st.markdown(ui.verification_card(response["verification"]), unsafe_allow_html=True)
    else:
        st.markdown('<div class="card"><h4>Claim check</h4><div class="muted">'
                    + ("No answer was written, so there is nothing to check." if not response["answered"]
                       else "The claim check was off for this question. Turn it on in the sidebar and ask again.")
                    + "</div></div>", unsafe_allow_html=True)

if section == "Compare searches":
    comparison = entry["comparison"]
    if comparison is None:
        st.markdown('<div class="muted">The comparison was not run for this question.</div>', unsafe_allow_html=True)
        if st.button("Run the comparison (free)", key=f"compare-{entry['id']}"):
            try:
                entry["comparison"] = client.search(entry["question"], options["strategy"],
                                                    ["hybrid", "dense", "keyword"], options["min_confidence"])
                st.rerun()
            except (ApiProblem, Unreachable) as error:
                st.markdown(problem_card(describe(error)), unsafe_allow_html=True)
    else:
        controls = st.columns([2, 2, 1])
        shown = controls[0].multiselect("Searches", ["hybrid", "dense", "keyword"], default=["hybrid", "dense"],
                                        key=f"modes-{entry['id']}")
        view_label = controls[1].segmented_control("View", ["Before reranking", "After reranking"],
                                                   default="Before reranking", key=f"view-{entry['id']}") or "Before reranking"
        view = "before" if view_label.startswith("Before") else "after"
        results = [r for r in comparison["results"] if r["mode"] in shown]
        if len(results) < 1:
            st.info("Choose at least one search.")
        else:
            if view == "after":
                finals = [{f["chunk_id"] for f in r["final"]} for r in results]
                same = len(results) > 1 and all(f == finals[0] for f in finals)
                note = ("These searches give the answer model exactly the same five chunks: reranking decides, "
                        "and it sees the same top 20 candidates.") if same else \
                    "These searches give the answer model different chunks. Highlighted ones appear in only one list."
            else:
                note = ("Before reranking: what each search found on its own. Arrows show how far the reranker "
                        "moves each chunk. Highlighted chunks appear in only one search's top 10.")
            st.markdown(f'<div class="muted" style="margin:.2rem 0 .8rem;font-size:.86rem">{esc(note)}</div>', unsafe_allow_html=True)
            columns = st.columns(len(results))
            for column, result in zip(columns, results):
                others = set()
                for other in results:
                    if other is not result:
                        items = other["candidates"] if view == "before" else other["final"]
                        others |= {i["chunk_id"] for i in items}
                if len(results) == 1:  # nothing to differ from: highlight nothing
                    others = {i["chunk_id"] for i in (result["candidates"] if view == "before" else result["final"])}
                column.markdown(ui.compare_column(result, view, others), unsafe_allow_html=True)
            usage = comparison["usage"]
            st.caption(f"{comparison['elapsed_seconds']:.1f} s | {usage['rerank_calls']} rerank call, "
                       f"${usage['rerank_cost_usd']:.4f} | no free-model request")

        st.markdown('<div class="section-title">Write both answers</div>', unsafe_allow_html=True)
        st.caption("Asks the answer model twice, hybrid and dense. Each takes about 4 free-model requests (2 with the claim check off).")
        if st.button("Write both answers", key=f"both-{entry['id']}"):
            entry["both"] = start(lambda: {m: client.ask(entry["question"], options["strategy"], m, options["verify"],
                                                         options["min_confidence"]) for m in ("hybrid", "dense")})
        if entry["both"] is not None:
            wait_for(entry["both"], WAIT_NOTE)
            if entry["both"].error:
                st.markdown(problem_card(entry["both"].error), unsafe_allow_html=True)
            elif entry["both"].result:
                entry["answers"] = entry["both"].result
        if entry["answers"]:
            for column, mode in zip(st.columns(2), ("hybrid", "dense")):
                reply = entry["answers"][mode]
                total = reply["confidence"].get("total")
                with column:
                    st.markdown(f'<div class="col-head"><h5>{esc(mode)}</h5>{ui.pill(f"confidence {total:.2f}" if total is not None else "no total", "info")}</div>',
                                unsafe_allow_html=True)
                    st.markdown(reply["answer"] if reply["answered"] else f"*No answer: {reply['refusal']['detail']}*")
                    st.caption("cited: " + (", ".join(str(n) for n in reply["cited"]) or "none"))

if section == "Run details":
    st.markdown(ui.stat_row([
        ("sources", str(len(response["sources"]))), ("cited", str(len(response["cited"]))),
        ("free requests", str(response["usage"]["free_requests"])), ("seconds", f'{response["elapsed_seconds"]:.1f}'),
    ]), unsafe_allow_html=True)
    st.download_button("Download this result (JSON)", json.dumps(response, indent=2, ensure_ascii=False),
                       file_name="rag-result.json", mime="application/json", key=f"download-{entry['id']}")
    st.json(response, expanded=False)

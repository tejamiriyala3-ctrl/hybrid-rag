"""The files a Render deployment depends on, checked without Render: the Blueprint, the pinned install,
and the public sample data that ships in the repository."""

import hashlib
import re
import shutil
import sqlite3
from pathlib import Path

import pytest
import yaml

from hybrid_rag.chunking import STRATEGIES
from hybrid_rag.dashboard.examples import DEFAULT_EXAMPLES
from hybrid_rag.embeddings import DEFAULT_MODEL
from hybrid_rag.indexing import check_index, load_indexes
from hybrid_rag.ingestion.loader import make_doc_id

ROOT = Path(__file__).resolve().parent.parent
SECRETS = {"OPENROUTER_API_KEY", "OPENROUTER_API_KEY_2", "API_TOKEN", "DASHBOARD_PASSWORD", "API_URL"}


@pytest.fixture(scope="module")
def blueprint():
    return yaml.safe_load((ROOT / "render.yaml").read_text())


def services(blueprint):
    return {s["name"]: s for s in blueprint["services"]}


def variables(service):
    return {v["key"]: v for v in service["envVars"]}


# --- render.yaml ---


def test_the_blueprint_has_two_free_python_web_services(blueprint):
    found = services(blueprint)
    assert set(found) == {"hybrid-rag-api", "hybrid-rag-dashboard"}
    for service in found.values():
        assert service["type"] == "web" and service["runtime"] == "python" and service["plan"] == "free"


def test_each_service_binds_to_all_interfaces_and_the_port_render_gives_it(blueprint):
    api, dashboard = services(blueprint)["hybrid-rag-api"], services(blueprint)["hybrid-rag-dashboard"]
    for service, module in ((api, "hybrid_rag.api"), (dashboard, "hybrid_rag.dashboard")):
        command = service["startCommand"]
        assert command.startswith(f"python -m {module}") and "--host 0.0.0.0" in command and "--port $PORT" in command
    assert "--no-browser" in dashboard["startCommand"]


def test_the_build_installs_the_pinned_list_then_the_package_without_resolving_again(blueprint):
    for service in blueprint["services"]:
        assert service["buildCommand"] == "pip install -r deploy/requirements.lock.txt && pip install --no-deps ."


def test_secrets_are_asked_for_by_render_and_never_written_in_the_file(blueprint):
    seen = set()
    for service in blueprint["services"]:
        for key, variable in variables(service).items():
            if key in SECRETS:
                seen.add(key)
                assert variable.get("sync") is False and "value" not in variable, key
            else:
                assert "value" in variable and variable.get("sync") is not False, key
    assert seen == SECRETS
    text = (ROOT / "render.yaml").read_text()
    assert not re.search(r"sk-or-|[A-Za-z0-9_\-]{40,}", text)  # nothing that looks like a key


def test_the_api_is_protected_and_reads_the_committed_sample(blueprint):
    api = variables(services(blueprint)["hybrid-rag-api"])
    assert api["API_PROTECT_QUESTIONS"]["value"] == "true" and api["DATA_DIR"]["value"] == "sample_data"
    assert api["OPENROUTER_EMBEDDING_MODEL"]["value"] == DEFAULT_MODEL  # the index was built with this one
    assert int(api["API_RATE_LIMIT_PER_MINUTE"]["value"]) > 0


def test_the_dashboard_needs_the_password_the_token_and_the_apis_address(blueprint):
    needed = {"API_URL", "API_TOKEN", "DASHBOARD_PASSWORD"}
    assert needed <= set(variables(services(blueprint)["hybrid-rag-dashboard"]))


def test_the_python_version_is_pinned_because_renders_default_is_newer_than_the_one_tested():
    assert (ROOT / ".python-version").read_text().strip() == "3.13"


# --- the pinned install ---


def test_every_line_of_the_lock_file_is_an_exact_version_and_nothing_is_for_development_only():
    lines = [l for l in (ROOT / "deploy" / "requirements.lock.txt").read_text().splitlines() if l.strip()]
    assert len(lines) > 50 and all(re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[^\s=]+", l) for l in lines), \
        [l for l in lines if "==" not in l]
    names = {l.split("==")[0].lower().replace("_", "-") for l in lines}
    assert {"fastapi", "uvicorn", "streamlit", "chromadb", "httpx", "openai", "numpy", "pypdf", "rank-bm25",
            "python-multipart"} <= names
    assert not names & {"pytest", "reportlab", "hybrid-rag"}  # pyyaml is also a runtime dependency of others


# --- the public sample that ships in the repository ---

SAMPLE = ROOT / "sample_data"
CORPUS = ROOT / "sample_corpus"


def test_every_strategys_committed_index_is_in_step_with_its_chunks_and_was_built_with_the_default_model(tmp_path):
    copy = tmp_path / "sample_data"  # opening a Chroma database writes to it, so the committed files stay untouched
    shutil.copytree(SAMPLE, copy)
    for strategy in STRATEGIES:
        assert check_index(copy, strategy) == [], strategy
        indexes = load_indexes(copy, strategy)
        assert len(indexes.chunks) >= 15 and indexes.collection.metadata["model"] == DEFAULT_MODEL


def test_the_sample_data_was_built_from_the_current_sample_corpus():
    built = {p.stem for p in (SAMPLE / "processed").glob("*.jsonl")}
    current = {make_doc_id(p.read_bytes()) for p in CORPUS.glob("*.md")}
    assert built == current and len(current) >= 6, "rebuild sample_data after changing sample_corpus"


def test_no_database_side_files_are_committed_that_a_running_service_would_lock_or_corrupt():
    leftovers = [p.name for p in SAMPLE.rglob("*") if p.suffix in (".wal", ".shm", ".lock", ".tmp") or p.name.endswith(("-wal", "-shm"))]
    assert leftovers == []


def test_the_example_questions_are_already_embedded_so_a_wake_up_spends_no_free_request():
    database = sqlite3.connect(SAMPLE / "cache" / "embeddings.sqlite")
    cached = {row[0] for row in database.execute("SELECT hash FROM vectors WHERE model = ?", (DEFAULT_MODEL,))}
    for question in DEFAULT_EXAMPLES:
        assert hashlib.sha256(question.encode("utf-8")).hexdigest() in cached, question
    database.close()


def test_the_sample_answers_the_examples_but_has_nothing_on_the_one_that_must_be_refused():
    text = " ".join(p.read_text().lower() for p in CORPUS.glob("*.md"))
    for needed in ("loss function", "overfitting", "gradient descent", "learning rate"):
        assert needed in text
    assert "transformer" not in text and "attention" not in text  # the refusal demo depends on this


def test_the_deployed_dashboard_is_set_to_be_light_on_a_fraction_of_a_cpu(blueprint):
    dashboard = variables(services(blueprint)["hybrid-rag-dashboard"])
    assert dashboard["DASHBOARD_TICK"]["value"] == "1" and dashboard["DASHBOARD_COMPARE_DEFAULT"]["value"] == "false"


# --- the README is the front door: its link, its warning and its pictures ---


def test_the_readme_has_the_live_link_the_first_load_warning_and_pictures_that_exist():
    readme = (ROOT / "README.md").read_text()
    assert "https://hybrid-rag-dashboard-" in readme and ".onrender.com" in readme
    assert "First load takes about a minute" in readme
    pictures = re.findall(r"\]\((docs/screenshots/[^)\s]+)\)", readme)
    assert {"docs/screenshots/demo.gif", "docs/screenshots/dashboard-answer.png",
            "docs/screenshots/dashboard-compare.png", "docs/screenshots/dashboard-refusal.png"} <= set(pictures)
    for picture in set(pictures):
        assert (ROOT / picture).is_file() and (ROOT / picture).stat().st_size > 10_000, picture


def test_the_sample_covers_the_topics_the_readme_promises():
    text = " ".join(p.read_text().lower() for p in CORPUS.glob("*.md"))
    for topic in ("union", "intersection", "bayes", "likelihood", "derivative", "dot product", "backpropagation"):
        assert topic in text, topic

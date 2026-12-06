# Hybrid RAG

A retrieval-augmented question-answering system that answers only from your documents, cites its sources by number,
checks each claim against the passage it cites, and says "I don't know" when the documents do not hold the answer.
It runs on free OpenRouter models.

## Live demo

**https://hybrid-rag-dashboard-58c2.onrender.com**

> **First load takes about a minute.** The demo runs on Render's free plan, which puts a service to sleep after 15 idle minutes and wakes it on the next visit. Please wait for the page: it continues by itself. The password is available on request.
>
> **No time to wait?** The animation and screenshots below were captured from the live system, answering from the public sample with real free models.

![A tour of the dashboard: a question, the answer with citations, the comparison and a refusal](docs/screenshots/demo.gif)

| An answer with citations, checks and confidence | Hybrid versus dense, before and after reranking | A refusal instead of a guess |
|---|---|---|
| [![answer](docs/screenshots/dashboard-answer.png)](docs/screenshots/dashboard-answer.png) | [![compare](docs/screenshots/dashboard-compare.png)](docs/screenshots/dashboard-compare.png) | [![refusal](docs/screenshots/dashboard-refusal.png)](docs/screenshots/dashboard-refusal.png) |

**What the demo knows.** Twelve short documents written for this project: learning algorithms, bag of words, regression, support vector machines, overfitting, gradient descent, vectors and notation, derivatives and gradients, probability (sets, union and intersection), Bayes' rule, maximum likelihood and MAP, and neural networks. Try "Explain intersection and union with examples." or "Why does overfitting happen?". Ask about something outside them, such as "What is the attention mechanism in a transformer?", and the system refuses and shows the closest passages instead of making something up.

## How it works

1. **Load** PDF, Markdown, HTML and text files into clean, labelled records.
2. **Chunk** them three ways (fixed size, structure-aware, semantic) so the strategies can be compared.
3. **Index** each strategy twice: embeddings in ChromaDB and an in-memory BM25 keyword index. Near-duplicate chunks are skipped.
4. **Retrieve** with dense search and keyword search, merged by weighted Reciprocal Rank Fusion, then **rerank** the top 20 to the best five.
5. **Answer** from those five chunks with numbered citations, using a chain of free models that falls through to the next one when a model is busy.
6. **Verify**: a second model checks every claim against the chunk it cites, and a confidence score is built from retrieval, citation coverage and completeness.
7. **Refuse** when the best chunk is not relevant enough, with the closest passages, the missing question words and the documents to check.

Around that core: an evaluation framework (a hand-checked golden set with a dev/test split, correctness, faithfulness, citation accuracy and retrieval relevance, and a chunking-strategy comparison), a FastAPI service and a Streamlit dashboard.

## Project tracker

The plan, the steps and their progress are tracked in Notion: **[RAG Pipeline With Hybrid Search Over Internal Documents](https://app.notion.com/p/2-RAG-Pipeline-With-Hybrid-Search-Over-Internal-Documents-426da0125d2580acbb56f2fd78ad98d4)**. A plain-language write-up of every finished step is in [`learning_log/`](learning_log/learning_log.md).

## Try it

**Run the tests (no key needed).** They use pretend models.

```bash
git clone https://github.com/tejamiriyala3-ctrl/hybrid-rag.git
cd hybrid-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

**Run the whole thing on the sample documents.** You need Python 3.11 or newer and a free [OpenRouter](https://openrouter.ai) key.
The repository ships a small public sample (`sample_corpus/`) and its prebuilt indexes (`sample_data/`).

```bash
cp .env.example .env        # then paste your key after OPENROUTER_API_KEY=
DATA_DIR=sample_data python -m hybrid_rag.api          # terminal 1: the service on http://127.0.0.1:8000 (docs at /docs)
python -m hybrid_rag.dashboard                         # terminal 2: the dashboard on http://localhost:8501
```

Or from the command line: `python -m hybrid_rag.answer "Why does overfitting happen?" --data-dir sample_data --confidence`

**Use your own documents.**

```bash
python -m hybrid_rag.ingestion path/to/your/files --data-dir data
python -m hybrid_rag.chunking --strategy fixed structure semantic --data-dir data
python -m hybrid_rag.indexing --strategy fixed structure semantic --data-dir data
```

## What is in the repository

| Folder | What it holds |
|---|---|
| `src/hybrid_rag/` | the pipeline (`ingestion`, `chunking`, `indexing`, `retrieval`, `answer`), the evaluation code (`evaluation`, `metrics`), the web service (`api`) and the dashboard (`dashboard`) |
| `tests/` | the tests (pretend models, no network) |
| `sample_corpus/`, `sample_data/` | a small public sample text and its prebuilt indexes |
| `golden_checks/` | ready-made scripts and notes for running every check, one step at a time |
| `learning_log/` | a plain-language write-up of every step: what, why, how it was built and what the results were |
| `deploy/`, `render.yaml` | the pinned install and the Render Blueprint |
| `docs/` | the OpenAPI document and screenshots |

## Settings

Copy `.env.example` to `.env`. The main ones are `OPENROUTER_API_KEY` (a second or third key from a different account adds more free requests), `OPENROUTER_EMBEDDING_MODEL`, `ANSWER_MODELS` and `MIN_RETRIEVAL_CONFIDENCE`. Never commit `.env`.

## Honest limits

- Free models allow only a limited number of requests a day (shared by embeddings and answers), and a verified answer takes about four of them and 20 to 60 seconds.
- The numbers measured during development come from a 60-question golden set written from one person's private machine-learning notes, so they are small-sample figures for one corpus. The notes themselves are not in the repository.
- A grade from the judge model is an opinion, not proof.
- The service and dashboard have no user accounts: a shared token and a shared password are the only protection.

## Deploying

`render.yaml` describes two free Render web services (the API and the dashboard) that serve the public sample.
On the free plan they sleep after 15 minutes without traffic and take about a minute to wake, and local files are lost on every restart,
which is why the sample's index is committed to the repository.

## Licence

MIT, see `LICENSE`. The text in `sample_corpus/` was written for this project and is under the same licence.

# Step 16 checks: the web service (FastAPI)

Open a terminal (VS Code: **Terminal -> New Terminal**) and start with:

```bash
cd "/Users/suryamiriyala/Desktop/Final 6 projects /Hybrid Rag"
```

## 1. The service's own tests (free)
Expect `37 passed`. They use pretend models and no network.
```bash
./golden_checks/09c_api_tests.sh
```

## 2. Start the service
Leave this terminal running (stop it with Ctrl+C).
```bash
./golden_checks/09a_api_start.sh
```
Then open **http://127.0.0.1:8000/docs** in a browser. Every endpoint can be tried there with the
"Try it out" button.

**Careful with uploads.** `POST /v1/ingest` (including "Try it out" on `/docs`) permanently adds the file
to the real `data/` folder that the golden set and the Step 13 to 15 numbers depend on. To experiment, work on a copy:
```bash
cp -R data /tmp/rag-data-copy
./golden_checks/09a_api_start.sh --data-dir /tmp/rag-data-copy
```

## 3. Try it from a second terminal
Health and documents are free; the question uses about 4 free-model requests.
```bash
./golden_checks/09b_api_try.sh
./golden_checks/09b_api_try.sh "Why does overfitting happen?"
```

## The endpoints
| Endpoint | What it does |
|---|---|
| `POST /v1/ask` | Answer with numbered citations, sources, claim-by-claim check, confidence by part, models and cost. A refusal is a normal reply with `answered: false`. |
| `GET /v1/documents` | Loaded documents and the chunks each strategy holds for them. |
| `POST /v1/ingest` | Upload a PDF, Markdown, HTML or text file (up to 20 MB) and add it to the index. |
| `GET /v1/health` | Is the index built, which models and how many keys. |

Options for `/v1/ask`: `strategy` (fixed, structure, semantic), `search` (hybrid or dense),
`verify` (false skips the judge and saves one request), `min_confidence`.

Settings (in `.env`, all optional): `API_TOKEN` (then `/v1/ingest` needs the header
`X-API-Key`), `API_RATE_LIMIT_PER_MINUTE` (default 20), `DATA_DIR`.

The OpenAPI document is saved in `docs/openapi.json`; rebuild it with
`.venv/bin/python -m hybrid_rag.api --export-openapi docs/openapi.json`.

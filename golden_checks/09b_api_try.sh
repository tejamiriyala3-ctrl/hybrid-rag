#!/usr/bin/env bash
# Step 16: try the running service from a second terminal (start it first with 09a_api_start.sh).
# health and documents are free. The question uses a few free-model requests (about 4).
# Usage:  ./09b_api_try.sh                 (health, documents, one question)
#         ./09b_api_try.sh "your question" (health, documents, your question)
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
URL="${API_URL:-http://127.0.0.1:8000}"
QUESTION="${1:-What are the three building blocks of a learning algorithm?}"
echo "== GET /v1/health"; curl -s "$URL/v1/health" | .venv/bin/python -m json.tool | head -12
echo; echo "== GET /v1/documents"; curl -s "$URL/v1/documents" | .venv/bin/python -c "
import json, sys
body = json.load(sys.stdin)
for d in body['documents']:
    print(f\"{d['source_file']}: {d['records']} records, chunks {d['chunks']}\")"
echo; echo "== POST /v1/ask: $QUESTION"
curl -s -X POST "$URL/v1/ask" -H 'content-type: application/json' \
  -d "$(.venv/bin/python -c 'import json,sys; print(json.dumps({"question": sys.argv[1]}))' "$QUESTION")" \
  | .venv/bin/python -c "
import json, sys
d = json.load(sys.stdin)
if 'error' in d:
    print('error:', d['error']['code'], '-', d['error']['message']); sys.exit(1)
print('answered:', d['answered'])
print(d['answer'] if d['answered'] else d['refusal']['detail'])
print()
for s in d['sources']:
    print(f\"  [{s['number']}] {s['source_file']} page {s['page_number']}  relevance {s['relevance']:.2f}\" + ('  <- cited' if s['cited'] else ''))
c = d['confidence']
print('confidence total', c['total'], '| retrieval', c['retrieval'], '| coverage', c['coverage'], '| completeness', c['completeness'], '| weakest', c['weakest'])
print('models', d['models']['answer'], '/', d['models']['judge'], '| free requests', d['usage']['free_requests'], '| seconds', d['elapsed_seconds'])"

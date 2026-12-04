#!/usr/bin/env bash
# Step 16: start the web service on http://127.0.0.1:8000 (stop it with Ctrl+C).
# Then open http://127.0.0.1:8000/docs in a browser to try every endpoint.
# Add --port 8100 to use another port, or --host 0.0.0.0 to reach it from other machines.
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.api "$@"

#!/usr/bin/env bash
# Step 17: start the dashboard (http://localhost:8501, opens in your browser). The web service must be
# running first: start it in another terminal with ./09a_api_start.sh.
# Stop with Ctrl+C. Options: --port 8600, --api-url http://127.0.0.1:8000, --no-browser
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.dashboard "$@"

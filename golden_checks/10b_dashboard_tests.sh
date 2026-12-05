#!/usr/bin/env bash
# Step 17: the dashboard's own tests plus the web service's (free, no network, pretend services).
# Expect 60 + 42 = 102 passed.
source "$(dirname "$0")/_common.sh"
run -m pytest tests/test_dashboard.py tests/test_api.py -q "$@"

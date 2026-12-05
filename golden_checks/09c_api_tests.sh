#!/usr/bin/env bash
# Step 16: the service's own tests (free, no network, pretend models). Expect 42 passed.
source "$(dirname "$0")/_common.sh"
run -m pytest tests/test_api.py -q "$@"

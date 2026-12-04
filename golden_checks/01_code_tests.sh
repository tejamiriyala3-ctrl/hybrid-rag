#!/usr/bin/env bash
# Normal test: do the code and its checks still work? Free, no API, takes a few seconds.
# Expect: "355 passed".
source "$(dirname "$0")/_common.sh"
run -m pytest -q "$@"

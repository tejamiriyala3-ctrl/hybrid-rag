#!/usr/bin/env bash
# TEST set (held out), retrieval only. Run once, at the very end. It asks you to confirm.
source "$(dirname "$0")/_common.sh"
confirm_test_run
run -m hybrid_rag.evaluation --split test "$@"

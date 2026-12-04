#!/usr/bin/env bash
# Measures the correctness judge on 6 hand-made answers whose right grade is known
# (evaluation/correctness_cases.jsonl). Run it first, to know how far to trust the numbers.
# Cost: 1 free-model request.
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.metrics --judge-test "$@"

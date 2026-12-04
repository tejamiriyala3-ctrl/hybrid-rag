#!/usr/bin/env bash
# DEV set, full answers PLUS the judge and the confidence score: also checks that each cited
# source supports its claim (verification) and gives a 0-to-1 confidence made of retrieval,
# citation coverage and completeness.
# Cost: about 68 free-model requests. Split it across days with --only if needed:
#   ./04b_dev_answers_confidence.sh --only g01 g03 g05 g06
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.answer --check --split dev --confidence "$@"

#!/usr/bin/env bash
# Is the golden question file sound? Free, no API.
#   1. --validate: counts per kind and split, evidence found exactly once, every piece of
#      evidence reachable by all three chunking strategies, pages covered.
#   2. --list (dev): prints every dev question with its answer and evidence, for review.
# To list the test questions too:  ./02_check_golden_file.sh --split test
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.evaluation.golden --validate || exit 1
echo
echo "---------------- the questions (dev split; add --split test or --split all) ----------------"
run -m hybrid_rag.evaluation.golden --list --split dev "$@"

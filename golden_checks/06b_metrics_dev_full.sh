#!/usr/bin/env bash
# DEV set, the full Step 14 suite: answers every question, then one judge request per answer
# grades correctness, faithfulness and citation accuracy. Prints a report per kind of question,
# saves the run in evaluation/runs/ and compares it with the previous dev run.
# Cost: not yet measured over a full run. A first check used 14 free-model requests for 3 answers,
# so expect between 70 and 150. Split it across days with --only, for example:
#   ./06b_metrics_dev_full.sh --only g01 g03 g05 g06
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.metrics --split dev "$@"

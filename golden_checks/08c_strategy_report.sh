#!/usr/bin/env bash
# Step 15, the comparison report. Reads only the results saved in evaluation/runs/: it asks no
# question and makes no request, so it is free and can be run as often as you like.
# For each strategy the latest saved result of every question is used, and only the questions all
# three strategies were scored on are compared. The report is saved in evaluation/reports/.
# Usage:  ./08c_strategy_report.sh                    (full runs: correctness, faithfulness, ...)
#         ./08c_strategy_report.sh --mode retrieval   (retrieval-only runs)
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.metrics.compare --split dev "$@"

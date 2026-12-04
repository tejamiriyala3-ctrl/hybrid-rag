#!/usr/bin/env bash
# Step 15, DEV set, retrieval only, for all three chunking strategies, then the comparison report.
# No answer or judge request: the questions are embedded from the saved copy and only reranking
# costs money (about a cent for all three).
source "$(dirname "$0")/_common.sh"
for strategy in fixed structure semantic; do
  echo "== $strategy =="
  run -m hybrid_rag.metrics --retrieval-only --split dev --strategy "$strategy" --no-compare "$@" | tail -4
done
run -m hybrid_rag.metrics.compare --split dev --mode retrieval

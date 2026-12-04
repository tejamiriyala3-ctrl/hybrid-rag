#!/usr/bin/env bash
# Step 15, DEV set, the FULL Step 14 suite for ONE chunking strategy. The result is saved, and
# the comparison report (08c) reads it later, so the three strategies can be run on different days.
# Usage:  ./08b_strategy_full_run.sh fixed|structure|semantic [--only g01 g03 ...]
# Cost: between 70 and 150 free-model requests per strategy. Use --only to split a strategy over days.
source "$(dirname "$0")/_common.sh"
strategy="${1:?usage: 08b_strategy_full_run.sh fixed|structure|semantic [--only ids...]}"
shift
run -m hybrid_rag.metrics --split dev --strategy "$strategy" --no-compare "$@"

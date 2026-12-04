#!/usr/bin/env bash
# TEST set (held out), the full Step 14 suite. Run this ONCE, at the very end, and never change
# anything because of what it shows. The command itself asks you to type  test  first.
# Cost: about 20 questions' worth of free-model requests (see 06b), or add --retrieval-only (free).
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.metrics --split test "$@"

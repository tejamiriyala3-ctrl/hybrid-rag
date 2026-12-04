#!/usr/bin/env bash
# DEV set, retrieval relevance only (Step 14): for every question, how many of the required
# evidence groups are among the 5 chunks the answer model would see, at which rank, and whether
# the refusal gate would refuse the no-answer questions. No answer or judge request is made,
# so run it after every change to chunking, weights, reranking or the threshold.
# Cost: free (question embeddings are saved) plus about a quarter of a cent of reranking.
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.metrics --retrieval-only --split dev "$@"

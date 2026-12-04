#!/usr/bin/env bash
# DEV set, retrieval plus reranking: what does the reranker change, and how do the best
# relevance scores of the unanswerable questions compare with the answerable ones (the
# refusal threshold)? No answer model; reranking costs about one cent.
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.evaluation --split dev --rerank "$@"

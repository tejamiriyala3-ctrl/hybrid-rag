#!/usr/bin/env bash
# DEV set, retrieval only: does each search (dense, keyword, hybrid) put the evidence near the
# top, for each chunking strategy? Uses no answer model; the questions' embeddings are saved,
# so it normally costs nothing.
# Use it every time you change chunking, search weights or the like.
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.evaluation --split dev "$@"

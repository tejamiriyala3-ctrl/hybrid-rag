#!/usr/bin/env bash
# DEV set, full answers: asks every dev question, then reports whether each was answered or
# refused, whether the answer was among the 5 chunks shown and a cited chunk holds it, and
# whether any citation number is invalid.
# Cost: about 34 free-model requests (both keys allow 100 a day; they reset at 05:30 IST).
# Run part of it:  ./04a_dev_answers.sh --only g01 g03 m02
source "$(dirname "$0")/_common.sh"
run -m hybrid_rag.answer --check --split dev "$@"

#!/usr/bin/env bash
# TEST set (held out), full answers with verification and confidence. Run once, at the very
# end. It asks you to confirm. Cost: about 34 free-model requests.
source "$(dirname "$0")/_common.sh"
confirm_test_run
run -m hybrid_rag.answer --check --split test --confidence "$@"

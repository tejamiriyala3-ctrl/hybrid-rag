# Shared by every script in this folder. You do not run this file.

# Always work from the project folder, wherever the script is started from.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
ROOT="$(pwd)"

# Run the project's Python and hide the harmless PDF-reader warnings.
run() {
  "$ROOT/.venv/bin/python" "$@" 2> >(grep -v -E "Ignoring wrong pointing|fontTools" >&2)
}

# For the held-out test set: make you confirm, because it should be run once, at the end.
confirm_test_run() {
  echo "HELD-OUT TEST SET"
  echo "Run this ONCE, at the very end. Never change anything (prompts, weights, thresholds,"
  echo "chunking) because of what it shows. If you do, those questions become dev questions."
  read -r -p "Type  test  to continue: " answer
  [ "$answer" = "test" ] || { echo "Not run."; exit 1; }
}

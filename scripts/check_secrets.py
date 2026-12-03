"""Look for the secret values of .env inside the files you are about to commit.

    python scripts/check_secrets.py            # the files staged with git add
    python scripts/check_secrets.py --all      # every file git would add (not ignored)

Run it after `git add` and before `git commit`. It checks the value of every variable
in .env whose name contains KEY, TOKEN, SECRET or PASSWORD, in plain files and in the
text of PDFs. It prints names and counts only, never a value. Exit status 1 means a
secret was found: do not commit.
"""

import io
import re
import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader


def secrets_in_env(env_file: Path) -> dict[str, str]:
    found = {}
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        value = value.strip().strip("'\"")
        if value and re.search(r"KEY|TOKEN|SECRET|PASSWORD", name, re.I) and len(value) >= 8:
            found[name.strip()] = value
    return found


def git(*arguments: str) -> bytes:
    return subprocess.run(["git", *arguments], capture_output=True, check=True).stdout


def main() -> int:
    everything = "--all" in sys.argv
    env_file = Path(".env")
    if not env_file.exists():
        print("no .env file here, so there is nothing to look for")
        return 0
    secrets = secrets_in_env(env_file)
    print("secret variables checked:", ", ".join(sorted(secrets)) or "none")

    if everything:
        paths = git("ls-files", "-co", "--exclude-standard", "-z").decode().split("\0")
    else:
        paths = git("diff", "--cached", "--name-only", "--diff-filter=d", "-z").decode().split("\0")  # not deleted files
    paths = [p for p in paths if p]
    if not paths:
        print("no files to check. Did you run git add?")
        return 1

    hits = []
    for path in paths:
        blob = Path(path).read_bytes() if everything else git("show", f":{path}")
        texts = [blob.decode("utf-8", "ignore")]
        if path.endswith(".pdf"):
            try:
                texts.append("\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(blob)).pages))
            except Exception:  # noqa: BLE001 - a PDF that cannot be read is still searched as raw bytes
                print("could not read the text of", path)
        for name, value in secrets.items():
            # the whole value, and 12-character pieces of it (a PDF may break a line in the middle)
            pieces = [value] + [value[i : i + 12] for i in range(0, len(value) - 11, 6)]
            if any(piece in text for text in texts for piece in pieces):
                hits.append((path, name))
    print(f"files checked: {len(paths)}")
    if hits:
        for path, name in hits:
            print(f"FOUND {name} in {path}")
        print("Do NOT commit. Remove the secret from that file first.")
        return 1
    print("no secrets found")
    return 0


if __name__ == "__main__":
    sys.exit(main())

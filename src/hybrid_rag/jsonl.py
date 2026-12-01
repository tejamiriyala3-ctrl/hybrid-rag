"""Reading and writing JSONL files: one JSON record per line."""

import json
import os
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path


def write_jsonl(path: Path, records: Iterable) -> None:
    """Write dataclass records, replacing the file only once it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    # Swap in the finished file, so a crash cannot leave a half-written one behind.
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict]:
    # Split on "\n" only: text may contain other characters that count as line breaks.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]

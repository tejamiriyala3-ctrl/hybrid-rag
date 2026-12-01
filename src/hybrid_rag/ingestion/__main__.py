"""Command line:  python -m hybrid_rag.ingestion <file or folder>"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from .loader import ingest_path, reprocess


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_rag.ingestion",
        description="Load documents into clean, labelled text records.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("path", nargs="?", type=Path, help="file or folder to load")
    action.add_argument(
        "--reprocess", action="store_true", help="rebuild records from the stored originals"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="default: data")
    args = parser.parse_args()

    if args.reprocess:
        results = reprocess(args.data_dir)
    elif args.path.exists():
        results = ingest_path(args.path, args.data_dir)
    else:
        parser.error(f"no such file or folder: {args.path}")

    for result in results:
        info = f"{result.records} records" if result.status == "loaded" else result.detail
        if result.replaced:
            info += " (replaced older version)"
        print(f"{result.status:<12} {result.source_file:<40} {info}")

    totals = Counter(result.status for result in results)
    summary = ", ".join(f"{count} {status}" for status, count in sorted(totals.items()))
    print(f"\n{summary or 'no files found'} | {sum(r.records for r in results)} records written")
    return 1 if totals["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

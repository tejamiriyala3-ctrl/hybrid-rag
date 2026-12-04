"""Command line:  python -m hybrid_rag.api   (starts the service on http://127.0.0.1:8000)"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .app import create_app, data_dir_setting
from .service import Service, openapi_json


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m hybrid_rag.api", description="Run the Hybrid RAG web service.")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to be reachable from other machines (Docker)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=None, help="default: DATA_DIR in .env, else data")
    parser.add_argument("--export-openapi", type=Path, default=None, metavar="FILE",
                        help="write the OpenAPI document to this file and exit (nothing is started)")
    args = parser.parse_args()
    load_dotenv(Path(".env"))  # real environment variables take priority
    try:
        app = create_app(Service(args.data_dir or data_dir_setting()))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.export_openapi:
        args.export_openapi.parent.mkdir(parents=True, exist_ok=True)
        args.export_openapi.write_text(openapi_json(app) + "\n", encoding="utf-8")
        print(f"wrote {args.export_openapi}")
        return 0
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())

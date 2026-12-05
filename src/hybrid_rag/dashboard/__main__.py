"""Command line:  python -m hybrid_rag.dashboard   (opens the dashboard on http://localhost:8501)"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from .client import DEFAULT_URL

THEME = {
    "base": "dark", "primaryColor": "#22D3EE", "backgroundColor": "#050813",
    "secondaryBackgroundColor": "#0A0F20", "textColor": "#E7ECF6",
}


def command(port: int, host: str, headless: bool, production: bool = False) -> list[str]:
    app = Path(__file__).with_name("app.py")
    parts = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(port),
             "--server.address", host, "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal"]
    if headless:
        parts += ["--server.headless", "true"]
    if production:
        # Without the watchdog package Streamlit polls every source file for changes, and a server with a
        # fraction of a CPU spends much of its time doing that. A deployed page never edits its own code.
        parts += ["--server.fileWatcherType", "none", "--server.runOnSave", "false"]
    for key, value in THEME.items():
        parts += [f"--theme.{key}", value]
    return parts


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m hybrid_rag.dashboard", description="Run the Hybrid RAG dashboard.")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to be reachable from other machines (Docker)")
    parser.add_argument("--api-url", default=None, help=f"the web service's address (default: API_URL in .env, else {DEFAULT_URL})")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()
    load_dotenv(Path(".env"))  # real environment variables take priority
    os.environ["API_URL"] = args.api_url or os.environ.get("API_URL", "").strip() or DEFAULT_URL
    print(f"dashboard: http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
          f"  (service: {os.environ['API_URL']})")
    return subprocess.call(command(args.port, args.host, args.no_browser, production=bool(os.environ.get("RENDER"))))


if __name__ == "__main__":
    sys.exit(main())

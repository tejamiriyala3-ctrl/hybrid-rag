"""The web service: routes, errors, the optional upload token and a per-client rate limit."""

import hmac
import os
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException as StarletteHTTPException

from .models import (
    AskRequest,
    AskResponse,
    DocumentsResponse,
    ErrorResponse,
    HealthResponse,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    Strategy,
)
from .service import Service, ServiceError, TooLarge, Unprocessable

VERSION = "1.0.0"
DEFAULT_RATE_LIMIT = 20  # questions per client per minute; each one uses free-model requests

DESCRIPTION = """
Ask questions of a set of documents and get an answer written only from them, with numbered
citations, a check that each citation supports its claim, and a confidence score broken down by part.

* **Hybrid search**: meaning-based (dense) and keyword (BM25) search merged by Reciprocal Rank Fusion,
  reranked, and the best five chunks shown to the answer model.
* **No guessing**: when the closest chunk is not relevant enough, or the model says the documents do
  not hold the answer, the reply is a refusal that lists what was found and where to look. It is a
  normal 200 reply with `answered: false`, not an error.
* **Free models**: answers and judging use free OpenRouter models, which allow a limited number of
  requests a day. Each question uses a few of them.
"""

TAGS = [
    {"name": "questions", "description": "Ask a question of the indexed documents."},
    {"name": "documents", "description": "List and add documents."},
    {"name": "system", "description": "Is the service ready, and with what settings."},
]

ERRORS = {
    422: {"model": ErrorResponse, "description": "The request is not valid."},
    503: {"model": ErrorResponse, "description": "An index is not built, is being updated, or a service it needs is unavailable."},
}


def data_dir_setting() -> Path:
    """DATA_DIR from the settings; an empty value (as in .env.example) means the default folder."""
    return Path(os.environ.get("DATA_DIR", "").strip() or "data")


def rate_limit_setting() -> int:
    setting = os.environ.get("API_RATE_LIMIT_PER_MINUTE", "").strip()
    if not setting:
        return DEFAULT_RATE_LIMIT
    try:
        value = int(setting)
    except ValueError:
        value = -1
    if value < 0:
        raise ValueError(f"API_RATE_LIMIT_PER_MINUTE must be a whole number from 0 up, not '{setting}'")
    return value


class RateLimiter:
    """At most `limit` calls per client in any `window` seconds. 0 turns it off."""

    def __init__(self, limit: int, window: float = 60.0) -> None:
        self.limit, self.window = limit, window
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def wait_time(self, client: str) -> float:
        """0 if the call may go ahead (and is counted), otherwise the seconds to wait."""
        if self.limit <= 0:
            return 0.0
        now = time.monotonic()
        with self._lock:
            calls = self._calls[client]
            while calls and now - calls[0] >= self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return self.window - (now - calls[0])
            calls.append(now)
            return 0.0


class RateLimited(ServiceError):
    status, code = 429, "rate_limited"


class Unauthorized(ServiceError):
    status, code = 401, "unauthorized"


def _error(status: int, code: str, message: str, detail: object = None, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "detail": detail}}, status, headers=headers)


def protect_setting() -> bool:
    """Should questions, searches and the document list need the token too? On when API_PROTECT_QUESTIONS is
    true, and always on Render, where the service is public and every question spends free-model requests."""
    return os.environ.get("API_PROTECT_QUESTIONS", "").strip().lower() in ("1", "true", "yes", "on") or bool(
        os.environ.get("RENDER")
    )


def create_app(
    service: Service | None = None, api_token: str | None = None, rate_limit: int | None = None,
    protect_questions: bool | None = None,
) -> FastAPI:
    """The settings API_TOKEN, API_RATE_LIMIT_PER_MINUTE and API_PROTECT_QUESTIONS fill in what is not given.

    The service refuses to start unprotected on a public host: when the questions are protected, or the
    service runs on Render, there must be a token.
    """
    token = (os.environ.get("API_TOKEN", "") if api_token is None else api_token).strip()
    protect = protect_setting() if protect_questions is None else protect_questions
    if (protect or os.environ.get("RENDER")) and not token:
        raise ValueError(
            "API_TOKEN is not set. A public service must not run open: set API_TOKEN to a long random value "
            "(for example from: python3 -c \"import secrets; print(secrets.token_urlsafe(32))\")."
        )
    service = service or Service(data_dir_setting())
    if rate_limit is None:
        rate_limit = rate_limit_setting()
    limiter = RateLimiter(rate_limit)
    key_header = APIKeyHeader(
        name="X-API-Key", auto_error=False,
        description="Required for /v1/ingest when the server has API_TOKEN set, and for questions, searches and "
        "the document list too when API_PROTECT_QUESTIONS is on (always on Render).",
    )

    app = FastAPI(
        title="Hybrid RAG API", version=VERSION, description=DESCRIPTION, openapi_tags=TAGS,
        license_info={"name": "MIT", "identifier": "MIT"},
    )

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, error: ServiceError):
        headers = {"Retry-After": str(error.retry_after)} if error.retry_after else None
        return _error(error.status, error.code, error.message, error.detail, headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        fields = [{"field": ".".join(str(p) for p in e["loc"][1:]) or str(e["loc"][0]), "problem": e["msg"]}
                  for e in error.errors()]
        return _error(422, "invalid_request", "the request is not valid", fields)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: StarletteHTTPException):
        codes = {404: "not_found", 405: "method_not_allowed"}
        return _error(error.status_code, codes.get(error.status_code, "http_error"), str(error.detail))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, error: Exception):
        return _error(500, "internal_error", "something went wrong on the server")

    def limit_questions(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        wait = limiter.wait_time(client)
        if wait > 0:
            raise RateLimited(
                f"too many questions: at most {rate_limit} a minute, because each one uses free-model requests",
                retry_after=int(wait) + 1,
            )

    def check_token(supplied: str | None, what: str) -> None:
        if not (supplied and hmac.compare_digest(supplied.encode(), token.encode())):
            raise Unauthorized(f"{what} needs the X-API-Key header")

    def require_token(supplied: str | None = Depends(key_header)) -> None:
        if token:
            check_token(supplied, "adding documents")

    def require_token_for_questions(supplied: str | None = Depends(key_header)) -> None:
        if protect:  # checked before the rate limit, so strangers cannot use up a legitimate client's allowance
            check_token(supplied, "this request")

    @app.post("/v1/ask", response_model=AskResponse, tags=["questions"], summary="Ask a question",
              responses={**ERRORS, 429: {"model": ErrorResponse, "description": "Too many questions."}},
              dependencies=[Depends(require_token_for_questions), Depends(limit_questions)])
    def ask(request: AskRequest) -> AskResponse:
        """Answer from the documents with numbered citations, or refuse and show what was found.

        The reply holds the answer, the retrieved chunks best first (`sources`, with the cited ones marked),
        the claim-by-claim check (`verification`), the confidence score by part, the models used and what
        the request cost. `verify: false` skips the judge (one request fewer) and leaves the coverage and
        completeness parts of the confidence unknown.
        """
        return service.ask(request)

    @app.post("/v1/search", response_model=SearchResponse, tags=["questions"], summary="Compare the searches",
              responses={**ERRORS, 429: {"model": ErrorResponse, "description": "Too many questions."}},
              dependencies=[Depends(require_token_for_questions), Depends(limit_questions)])
    def search(request: SearchRequest) -> SearchResponse:
        """Retrieval only: no answer model is asked, so it uses no free-model request.

        For each requested search (hybrid, dense or keyword) it returns the first 10 candidates before
        reranking and the five chunks the answer model would see after reranking, and whether the best
        relevance is below the refusal threshold. One reranker call scores every chunk any search found.
        """
        return service.search(request)

    @app.get("/v1/documents", response_model=DocumentsResponse, tags=["documents"], summary="List documents",
             dependencies=[Depends(require_token_for_questions)])
    def documents() -> DocumentsResponse:
        """Every loaded document, how many chunks each strategy's index holds for it, and which
        strategies are missing it."""
        return service.documents()

    @app.post("/v1/ingest", response_model=IngestResponse, tags=["documents"], summary="Add a document",
              responses={**ERRORS, 401: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
                         413: {"model": ErrorResponse}, 415: {"model": ErrorResponse}},
              dependencies=[Depends(require_token)])
    def ingest(
        file: UploadFile = File(description="A PDF, Markdown, HTML or text file (up to 20 MB)."),
        strategy: Strategy = Form("structure", description="Chunking strategy to add it to: fixed or structure."),
    ) -> IngestResponse:
        """Load the file, chunk it, embed only the chunks not embedded before and add them to the index.

        Questions are turned away (503, with Retry-After) while this runs. If anything fails, the data is put
        back as it was. Uploading the same file again changes nothing; uploading a changed file with the same
        name replaces the old version. Semantic chunking is not offered here because it uses far too many
        free embedding requests.
        """
        name = Path(file.filename or "").name
        if not name or name.startswith("."):
            raise Unprocessable("the uploaded file has no usable name")
        data = file.file.read(service.max_upload_bytes + 1)
        if len(data) > service.max_upload_bytes:
            raise TooLarge(f"the file is larger than {service.max_upload_bytes // (1024 * 1024)} MB")
        with tempfile.TemporaryDirectory(prefix="rag-upload-") as folder:
            path = Path(folder) / name
            path.write_bytes(data)
            return service.ingest(path, name, strategy)

    @app.get("/v1/health", response_model=HealthResponse, tags=["system"], summary="Is the service ready")
    def health() -> HealthResponse:
        """Whether the default index is built, the models in use and how many keys are configured."""
        return service.health(bool(token), rate_limit)

    return app


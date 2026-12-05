"""The dashboard's only way to reach the pipeline: the web service's HTTP API."""

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"
ASK_TIMEOUT = 240.0  # free models are slow, and a question may try several of them
QUICK_TIMEOUT = 30.0


class Unreachable(Exception):
    """The service did not answer at all (not started, or the address is wrong)."""


class Waking(Unreachable):
    """The service may just be waking up: free hosting puts a service to sleep after 15 idle minutes.

    The host's own proxy answers a sleeping service with a timeout or a plain-text 502, 503 or 504,
    which is different from the service's own JSON errors and from a refused connection.
    """


class ApiProblem(Exception):
    """The service answered with an error. `code` and `message` come from its JSON error."""

    def __init__(self, status: int, code: str, message: str, detail: object = None, retry_after: int | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.detail, self.retry_after = status, code, message, detail, retry_after


class ApiClient:
    def __init__(self, base_url: str = DEFAULT_URL, http: httpx.Client | None = None, token: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"X-API-Key": token} if token else {}
        self.http = http or httpx.Client(base_url=self.base_url, headers=headers)

    def _call(self, method: str, path: str, timeout: float, wake: bool = False, **options) -> dict:
        """`wake`: a timeout means the service may be waking up, not that this one request was too slow."""
        try:
            reply = self.http.request(method, path, timeout=timeout, **options)
        except httpx.ConnectError as error:
            raise Unreachable(f"nothing is answering at {self.base_url}") from error
        except httpx.TimeoutException as error:
            if wake:
                raise Waking(f"{self.base_url} did not answer within {int(timeout)} seconds") from error
            raise ApiProblem(504, "timeout", f"the service took longer than {int(timeout)} seconds to reply") from error
        except httpx.HTTPError as error:
            raise Unreachable(f"could not talk to {self.base_url}: {error}") from error
        if reply.is_success:
            return reply.json()
        try:
            error = reply.json()["error"]
            code, message, detail = error["code"], error["message"], error.get("detail")
        except (ValueError, KeyError, TypeError):
            if reply.status_code in (502, 503, 504):  # the host's proxy, not the service: it is starting up
                raise Waking(f"{self.base_url} is not responding yet (HTTP {reply.status_code})") from None
            code, message, detail = "http_error", f"the service replied {reply.status_code}", None
        retry = reply.headers.get("Retry-After")
        raise ApiProblem(reply.status_code, code, message, detail, int(retry) if retry and retry.isdigit() else None)

    def health(self) -> dict:
        return self._call("GET", "/v1/health", QUICK_TIMEOUT, wake=True)

    def documents(self) -> dict:
        return self._call("GET", "/v1/documents", QUICK_TIMEOUT)

    def ask(self, question: str, strategy: str, search: str, verify: bool, min_confidence: float | None) -> dict:
        body = {"question": question, "strategy": strategy, "search": search, "verify": verify}
        if min_confidence is not None:
            body["min_confidence"] = min_confidence
        return self._call("POST", "/v1/ask", ASK_TIMEOUT, json=body)

    def search(self, question: str, strategy: str, modes: list[str], min_confidence: float | None) -> dict:
        body = {"question": question, "strategy": strategy, "modes": modes}
        if min_confidence is not None:
            body["min_confidence"] = min_confidence
        return self._call("POST", "/v1/search", ASK_TIMEOUT, json=body)

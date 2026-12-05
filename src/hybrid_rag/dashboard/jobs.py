"""Slow requests that outlive a page rerun.

Streamlit stops a running script whenever the reader touches anything (a toggle, a sidebar
button). A question takes up to a minute and spends free-model requests, so its result must
not die with the script: the request runs in a worker thread, writes its result into a `Job`,
and any later run of the page finds the finished (or still running) job and picks it up.
"""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dashboard")


class Job:
    def __init__(self, work: Callable[[], object], describe: Callable[[Exception], dict | None]) -> None:
        self.started = time.monotonic()
        self.result: object = None
        self.error: dict | None = None
        self._done = threading.Event()
        self._work, self._describe = work, describe
        _POOL.submit(self._run)

    def _run(self) -> None:
        try:
            self.result = self._work()
        except Exception as error:  # noqa: BLE001 - whatever happens, the page must be able to show it
            self.error = self._describe(error) or {"title": "Something went wrong", "message": str(error)}
        finally:
            self._done.set()

    @property
    def running(self) -> bool:
        return not self._done.is_set()

    @property
    def seconds(self) -> float:
        return time.monotonic() - self.started

    def wait(self, timeout: float) -> bool:
        """Wait up to `timeout` seconds. True when the job has finished."""
        return self._done.wait(timeout)

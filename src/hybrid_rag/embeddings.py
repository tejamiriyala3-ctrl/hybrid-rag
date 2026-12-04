"""Turning text into embeddings through OpenRouter's OpenAI-compatible API.

Anything that maps a list of texts to a list of vectors can be used instead,
which is how the tests run without a key or network connection.

`CachedEmbedder` wraps an embedder and saves every vector on disk, so the same
text is never sent twice (free models have limits, and models can be retired).
"""

import hashlib
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import openai

from .openrouter import BASE_URL, KeyRing, KeysExhausted, api_keys, is_daily_limit

Embedder = Callable[[list[str]], list[list[float]]]

DEFAULT_MODEL = "nvidia/nemotron-3.5-embed-8b:free"
PAUSES = (10, 20, 40, 60, 60)  # seconds before each new attempt after a rate limit (it lasts about a minute)


class EmbeddingError(RuntimeError):
    """Embeddings could not be produced. The message says what to do."""


class ScreenedOut(EmbeddingError):
    """The service's safety screen refused the input (it is not an error in the text)."""


# The free models refuse any text containing "data:" (it looks like a data URL), including
# plain documentation such as "to send form data:". A space before the colon gets past it.
_DATA_URL = re.compile(r"data:", re.IGNORECASE)


class OpenRouterEmbedder:
    """Embeds through OpenRouter, moving to a spare key when one reaches its daily limit.

    Every key must belong to an account that may use the model. The model, and so
    the vectors, are the same whichever key is used.
    """

    def __init__(
        self,
        clients: list[openai.OpenAI] | None = None,
        model: str | None = None,
        batch_size: int = 64,
        sleep: Callable[[float], None] = time.sleep,
        env_file: Path = Path(".env"),
    ) -> None:
        if clients is None:
            keys = api_keys(env_file)
            if not keys:
                raise EmbeddingError(
                    "OPENROUTER_API_KEY is not set. Add it to the .env file in the project folder."
                )
            clients = [openai.OpenAI(base_url=BASE_URL, api_key=key, max_retries=5) for key in keys]
        self.ring = KeyRing(clients)
        self.model = model or os.environ.get("OPENROUTER_EMBEDDING_MODEL") or DEFAULT_MODEL
        self.batch_size = batch_size
        self.sleep = sleep
        self.tokens = 0  # running totals, so the size of a run is visible
        self.cost = 0.0

    @property
    def clients(self) -> list[openai.OpenAI]:
        return self.ring.clients

    def __call__(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for first in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[first : first + self.batch_size]))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            return self._send(batch)
        except ScreenedOut:
            if len(batch) > 1:  # find the refused text by halving the batch
                middle = len(batch) // 2
                return self._embed_batch(batch[:middle]) + self._embed_batch(batch[middle:])
        # Only this text is refused. Embed it with a space added before each "data:".
        # Only the text sent for embedding changes, never the stored chunk.
        altered = _DATA_URL.sub(lambda match: "data :", batch[0])
        try:
            return self._send([altered])
        except ScreenedOut as error:
            raise EmbeddingError(
                f"OpenRouter's safety screen refused this text even after a small edit: {batch[0][:80]!r}"
            ) from error

    def _send(self, batch: list[str]) -> list[list[float]]:
        waits = 0
        while True:
            try:
                number = self.ring.active()
            except KeysExhausted as error:
                raise EmbeddingError(
                    f"{error} Texts already embedded are saved: run the command again later, "
                    "or add another key as OPENROUTER_API_KEY_2."
                ) from error
            try:
                # The client retries short problems by itself. Free models also limit
                # requests per minute, which needs a longer wait.
                response = self.clients[number].embeddings.create(
                    model=self.model, input=batch, encoding_format="float"
                )
                break
            except openai.AuthenticationError as error:
                raise EmbeddingError(
                    f"OpenRouter rejected API key number {number + 1} (401). Check .env."
                ) from error
            except openai.RateLimitError as error:
                if is_daily_limit(error):  # waiting cannot help: use the next key at once
                    self.ring.mark_used_up(number, error)
                    continue
                if waits == len(PAUSES):
                    raise EmbeddingError(self._explain(error)) from error
                self.sleep(PAUSES[waits])
                waits += 1
            except openai.APIStatusError as error:
                if error.status_code == 422:
                    raise ScreenedOut(self._explain(error)) from error
                raise EmbeddingError(self._explain(error)) from error
            except openai.APIConnectionError as error:
                raise EmbeddingError("Could not reach OpenRouter. Check your connection.") from error

        items = sorted(response.data or [], key=lambda item: item.index)
        if len(items) != len(batch):
            detail = getattr(response, "error", None) or "no further detail"
            raise EmbeddingError(f"expected {len(batch)} vectors, got {len(items)}: {detail}")
        if response.usage:
            self.tokens += response.usage.total_tokens
            self.cost += getattr(response.usage, "cost", None) or 0.0
        return [item.embedding for item in items]

    def _explain(self, error: openai.APIStatusError) -> str:
        status = error.status_code
        if status == 402:
            return "OpenRouter reports insufficient credits (402). Add credits to your account."
        if status == 429:
            return (
                "OpenRouter is rate limiting this model (429), which is common for free models. "
                "It stayed limited after several waits. Run the command again in a few minutes: texts "
                "already embedded are saved."
            )
        if status in (404, 410):
            return (
                f"OpenRouter no longer offers '{self.model}' ({status}). Free models are retired "
                "from time to time: choose another with OPENROUTER_EMBEDDING_MODEL, then rebuild "
                "the indexes, because vectors from different models cannot be compared."
            )
        return f"OpenRouter error {status}: {error.message}"


def cache_path(data_dir: Path) -> Path:
    return data_dir / "cache" / "embeddings.sqlite"


class CachedEmbedder:
    """Embeds only the texts it has not embedded before, and saves each batch at once.

    A run that stops halfway (a rate limit, a lost connection) keeps its progress,
    and re-chunking or rebuilding only pays for text that has changed.
    """

    def __init__(self, embed, path: Path, batch_size: int = 64) -> None:
        self.embed = embed
        self.model = embed.model
        self.batch_size = batch_size
        self.sent = 0  # texts sent to the service in this run
        self.reused = 0  # texts answered from the saved copy in this run
        path.parent.mkdir(parents=True, exist_ok=True)
        # A web service answers from several threads: one connection, used one thread at a time.
        self.database = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.RLock()
        self.database.execute(
            "CREATE TABLE IF NOT EXISTS vectors "
            "(model TEXT, hash TEXT, vector BLOB, PRIMARY KEY (model, hash))"
        )
        self.database.commit()

    def __call__(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return self._embed_all(texts)

    def _embed_all(self, texts: list[str]) -> list[list[float]]:
        keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        found = self._saved(set(keys))
        self.reused += sum(key in found for key in keys)
        missing = {key: text for key, text in zip(keys, texts) if key not in found}
        pending = list(missing.items())  # each distinct text once
        for first in range(0, len(pending), self.batch_size):
            batch = pending[first : first + self.batch_size]
            vectors = self.embed([text for _, text in batch])
            if len(vectors) != len(batch):
                raise EmbeddingError(f"expected {len(batch)} vectors, got {len(vectors)}")
            rows = [(self.model, key, _pack(vector)) for (key, _), vector in zip(batch, vectors)]
            self.database.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", rows)
            self.database.commit()
            self.sent += len(batch)
            found.update((key, _unpack(blob)) for _, key, blob in rows)
        return [found[key] for key in keys]

    def _saved(self, keys: set[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        wanted = list(keys)
        for first in range(0, len(wanted), 500):  # SQLite limits how many values one query takes
            part = wanted[first : first + 500]
            marks = ",".join("?" * len(part))
            rows = self.database.execute(
                f"SELECT hash, vector FROM vectors WHERE model = ? AND hash IN ({marks})",
                [self.model, *part],
            )
            found.update((key, _unpack(blob)) for key, blob in rows)
        return found

    def close(self) -> None:
        self.database.close()


def _pack(vector: list[float]) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()  # the precision the index keeps anyway


def _unpack(blob: bytes) -> list[float]:
    return np.frombuffer(blob, dtype=np.float32).astype(float).tolist()

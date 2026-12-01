"""Turning text into embeddings through OpenRouter's OpenAI-compatible API.

Anything that maps a list of texts to a list of vectors can be used instead,
which is how the tests run without a key or network connection.
"""

import os
from collections.abc import Callable
from pathlib import Path

import openai
from dotenv import load_dotenv

Embedder = Callable[[list[str]], list[list[float]]]

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/text-embedding-3-small"


class EmbeddingError(RuntimeError):
    """Embeddings could not be produced. The message says what to do."""


class OpenRouterEmbedder:
    def __init__(
        self,
        client: openai.OpenAI | None = None,
        model: str | None = None,
        batch_size: int = 64,
        env_file: Path = Path(".env"),
    ) -> None:
        if client is None:
            load_dotenv(env_file)  # real environment variables take priority
            api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if not api_key:
                raise EmbeddingError(
                    "OPENROUTER_API_KEY is not set. Add it to the .env file in the project folder."
                )
            client = openai.OpenAI(base_url=BASE_URL, api_key=api_key)
        self.client = client
        self.model = model or os.environ.get("EMBEDDING_MODEL") or DEFAULT_MODEL
        self.batch_size = batch_size
        self.tokens = 0  # running totals, so the cost of a run is visible
        self.cost = 0.0

    def __call__(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for first in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[first : first + self.batch_size]))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            # The client retries rate limits and temporary server errors by itself.
            response = self.client.embeddings.create(
                model=self.model, input=batch, encoding_format="float"
            )
        except openai.AuthenticationError as error:
            raise EmbeddingError("OpenRouter rejected the API key (401). Check .env.") from error
        except openai.APIStatusError as error:
            if error.status_code == 402:
                raise EmbeddingError(
                    "OpenRouter reports insufficient credits (402). Add credits to your account."
                ) from error
            raise EmbeddingError(f"OpenRouter error {error.status_code}: {error.message}") from error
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

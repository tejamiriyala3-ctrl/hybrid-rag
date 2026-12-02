"""Scoring how relevant texts are to a question, through OpenRouter's rerank API.

Anything that maps a question and a list of texts to one score per text can be
used instead, which is how the tests run without a key or network connection.
"""

import os
from collections.abc import Callable
from pathlib import Path

import openai
from dotenv import load_dotenv

from .openrouter import BASE_URL

Reranker = Callable[[str, list[str]], list[float]]  # one score per text, same order

DEFAULT_MODEL = "cohere/rerank-5-fast"


class RerankError(RuntimeError):
    """The texts could not be scored. The message says what to do."""


class OpenRouterReranker:
    def __init__(
        self,
        client: openai.OpenAI | None = None,
        model: str | None = None,
        env_file: Path = Path(".env"),
    ) -> None:
        if client is None:
            load_dotenv(env_file)  # real environment variables take priority
            api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if not api_key:
                raise RerankError(
                    "OPENROUTER_API_KEY is not set. Add it to the .env file in the project folder."
                )
            client = openai.OpenAI(base_url=BASE_URL, api_key=api_key)
        self.client = client
        self.model = model or os.environ.get("RERANK_MODEL") or DEFAULT_MODEL
        self.calls = 0  # running totals, so the cost of a run is visible
        self.tokens = 0
        self.cost = 0.0

    def __call__(self, question: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        try:
            # The client retries rate limits and temporary server errors by itself.
            response = self.client.post(
                "/rerank",
                cast_to=object,  # plain JSON: the openai package has no rerank method
                body={
                    "model": self.model,
                    "query": question,
                    "documents": documents,
                    "top_n": len(documents),  # a score for every document
                },
            )
        except openai.AuthenticationError as error:
            raise RerankError("OpenRouter rejected the API key (401). Check .env.") from error
        except openai.APIStatusError as error:
            if error.status_code == 402:
                raise RerankError(
                    "OpenRouter reports insufficient credits (402). Add credits to your account."
                ) from error
            raise RerankError(f"OpenRouter error {error.status_code}: {error.message}") from error
        except openai.APIConnectionError as error:
            raise RerankError("Could not reach OpenRouter. Check your connection.") from error

        scores = self._scores(response, len(documents))
        usage = response.get("usage") or {}
        self.calls += 1
        self.tokens += usage.get("total_tokens") or 0
        self.cost += usage.get("cost") or 0.0
        return scores

    @staticmethod
    def _scores(response: object, expected: int) -> list[float]:
        """The scores in the order the documents were sent (the reply is sorted)."""
        try:
            results = response["results"]
            scores = {item["index"]: float(item["relevance_score"]) for item in results}
        except (KeyError, TypeError, ValueError) as error:
            detail = response.get("error") if isinstance(response, dict) else None
            raise RerankError(
                f"unexpected reply from the reranker: {detail or 'no usable results'}"
            ) from error
        if len(results) != expected or set(scores) != set(range(expected)):
            raise RerankError(f"expected one score for each of {expected} texts")
        return [scores[index] for index in range(expected)]

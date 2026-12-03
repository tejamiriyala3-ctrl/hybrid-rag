"""Asking a language model, trying free OpenRouter models one after another.

A model that is rate limited, retired, down or silent is skipped at once and the
next one is asked. A daily limit belongs to the whole account, so it moves to the
next key (when you have one) and asks the same model again, not another model.

Anything that maps a list of messages to a `ChatReply` can be used instead, which
is how the tests run without a key or network connection.
"""

import copy
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import openai

from .openrouter import KeyRing, KeysExhausted, is_daily_limit, make_clients

Message = dict[str, str]

# Free models on OpenRouter, strongest first, checked on 2 December 2026. The list
# changes often: set ANSWER_MODELS in .env (comma separated) to use your own, and
# run `python -m hybrid_rag.answer --free-models` to see what is free today.
DEFAULT_MODELS = (
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-26b-a4b-it:free",
    "baidu/ernie-5.5-flash-preview:free",
    "nvidia/nemotron-3.5-lightning:free",
    "openrouter/free",  # OpenRouter picks any free model that is available
)
MAX_REQUESTS = 8  # per question, so one bad question cannot use up the day's free requests
MAX_TOKENS = 1000
PAUSE = 60  # seconds to wait when every model was only rate limited for the minute

_THINKING = re.compile(r"<think>.*?</think>|<think>.*\Z", re.DOTALL | re.IGNORECASE)
_DATA_URL = re.compile(r"data:", re.IGNORECASE)


class ChatError(RuntimeError):
    """No model answered. The message says why and what to do."""


@dataclass(frozen=True)
class ChatReply:
    text: str
    model: str  # the model that really answered (OpenRouter's own name for it)
    key_number: int  # 1 is the first key
    skipped: tuple[str, ...] = ()  # "model: reason" for each model asked before it


Chat = Callable[[list[Message]], ChatReply]


@dataclass(frozen=True)
class _Failure:
    kind: str  # "limited": may work again soon; "dead": do not ask again for this question
    reason: str


def clean_reply(text: str | None) -> str:
    """The reply without any visible thinking some models add."""
    return _THINKING.sub("", text or "").strip()


class ChatChain:
    def __init__(
        self,
        clients: list[openai.OpenAI] | None = None,
        models: list[str] | None = None,
        max_requests: int = MAX_REQUESTS,
        max_tokens: int = MAX_TOKENS,
        sleep: Callable[[float], None] = time.sleep,
        env_file: Path = Path(".env"),
    ) -> None:
        if clients is None:
            clients = make_clients(env_file)
            if not clients:
                raise ChatError(
                    "OPENROUTER_API_KEY is not set. Add it to the .env file in the project folder."
                )
        self.ring = KeyRing(clients)
        configured = os.environ.get("ANSWER_MODELS", "")
        self.models = models or [m.strip() for m in configured.split(",") if m.strip()] or list(DEFAULT_MODELS)
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.sleep = sleep
        self._requests = [0]  # running total, so the use of the free allowance is visible
        self._listed: set[str] | None | bool = False  # False: not asked yet

    @property
    def requests(self) -> int:
        return self._requests[0]

    def avoiding(self, model: str, max_tokens: int | None = None) -> "ChatChain":
        """The same chain, keys and request count, but asking `model` last.

        Used to have a different model judge an answer than the one that wrote it.
        A judge may be allowed a longer reply (`max_tokens`): models that think before
        they answer can use up a short limit and return nothing.
        `model` is the name a reply reported, which may carry a version after the
        name in the list, so a configured name that starts the reported one matches.
        """
        def same(configured: str) -> bool:
            stem = configured.removesuffix(":free")
            return model == configured or model.startswith(stem)

        other = copy.copy(self)  # shares the key ring and the request counter
        other.models = [m for m in self.models if not same(m)] + [m for m in self.models if same(m)]
        if max_tokens is not None:
            other.max_tokens = max_tokens
        return other

    def __call__(self, messages: list[Message]) -> ChatReply:
        failures: list[str] = []
        budget = [self.max_requests]
        dead: set[str] = set()
        listed = self._listing()
        for round_number in range(2):
            limited = False
            for model in self.models:
                if model in dead:
                    continue
                if listed is not None and model not in listed:
                    dead.add(model)
                    failures.append(f"{model}: no longer offered by OpenRouter")
                    continue
                if budget[0] <= 0:
                    break
                outcome = self._ask(model, messages, budget, failures)
                if isinstance(outcome, ChatReply):
                    return replace(outcome, skipped=tuple(failures))
                failures.append(f"{model}: {outcome.reason}")
                if outcome.kind == "dead":
                    dead.add(model)
                else:
                    limited = True
            if round_number == 1 or not limited or budget[0] <= 0:
                break
            self.sleep(PAUSE)  # every failure was a one-minute limit: wait it out once
        raise ChatError(
            "No model answered. " + "; ".join(failures)
            + f". At most {self.max_requests} requests are made per question."
        )

    def _ask(
        self, model: str, messages: list[Message], budget: list[int], failures: list[str]
    ) -> ChatReply | _Failure:
        altered = False
        while True:
            if budget[0] <= 0:
                return _Failure("limited", "the request limit for this question was reached")
            try:
                number = self.ring.active()
            except KeysExhausted as error:
                raise ChatError(f"{error} Models tried: {'; '.join(failures) or 'none'}.") from error
            budget[0] -= 1
            self._requests[0] += 1
            try:
                response = self.ring.clients[number].chat.completions.create(
                    model=model, messages=messages, temperature=0, max_tokens=self.max_tokens
                )
            except openai.AuthenticationError as error:
                raise ChatError(
                    f"OpenRouter rejected API key number {number + 1} (401). Check .env."
                ) from error
            except openai.RateLimitError as error:
                if is_daily_limit(error):  # the whole account is done for the day: next key
                    self.ring.mark_used_up(number, error)
                    continue
                return _Failure("limited", "rate limited")
            except openai.APIStatusError as error:
                if error.status_code == 402:
                    raise ChatError(
                        "OpenRouter reports insufficient credits (402) for a model that is not free."
                    ) from error
                if error.status_code == 422 and not altered:
                    # The safety screen reads text such as "form data:" as a data URL.
                    messages = [{**m, "content": _DATA_URL.sub("data :", m["content"])} for m in messages]
                    altered = True
                    continue
                return _Failure("dead", f"error {error.status_code}")
            except openai.APIConnectionError:
                return _Failure("dead", "no connection")

            choice = (response.choices or [None])[0]
            text = clean_reply(choice.message.content if choice else None)
            if not text:
                reason = getattr(choice, "finish_reason", None) or "no reply"
                return _Failure("dead", f"empty reply ({reason})")
            return ChatReply(text, response.model or model, number + 1)

    def _listing(self) -> set[str] | None:
        """The models OpenRouter offers now, so retired ones cost no request. None if unknown."""
        if self._listed is False:
            try:
                data = self.ring.clients[0].get("/models", cast_to=object)
                self._listed = {entry["id"] for entry in data["data"]}
            except Exception:  # noqa: BLE001 - any failure just means "do not check"
                self._listed = None
        return self._listed


def free_text_models(client: openai.OpenAI) -> list[tuple[str, int]]:
    """The free models that answer in text now, as (id, context length), largest first."""
    data = client.get("/models", cast_to=object)["data"]
    found = []
    for entry in data:
        pricing = entry.get("pricing") or {}
        free = entry["id"].endswith(":free") or entry["id"] == "openrouter/free" or (
            str(pricing.get("prompt")) == "0" and str(pricing.get("completion")) == "0"
        )
        outputs = (entry.get("architecture") or {}).get("output_modalities") or []
        if free and outputs == ["text"]:
            found.append((entry["id"], entry.get("context_length") or 0))
    return sorted(found, key=lambda pair: (-pair[1], pair[0]))

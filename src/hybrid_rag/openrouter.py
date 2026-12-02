"""Settings and key handling shared by everything that talks to OpenRouter."""

import datetime
import os
import re
from pathlib import Path

import openai
from dotenv import load_dotenv

BASE_URL = "https://openrouter.ai/api/v1"

# OPENROUTER_API_KEY first, then OPENROUTER_API_KEY_2, _3 ... as spares.
KEY_NAMES = ["OPENROUTER_API_KEY", *(f"OPENROUTER_API_KEY_{n}" for n in range(2, 10))]


def api_keys(env_file: Path = Path(".env")) -> list[str]:
    """Every key that is set, in order, without repeats. Empty if none is set."""
    load_dotenv(env_file)  # real environment variables take priority
    keys: list[str] = []
    for name in KEY_NAMES:
        key = os.environ.get(name, "").strip()
        if key and key not in keys:
            keys.append(key)
    return keys


def is_daily_limit(error: openai.RateLimitError) -> bool:
    """Has the account used up its free-model requests for the day?

    Unlike a per-minute limit, waiting cannot fix it, and it applies to every free
    model at once: only another account's key helps.
    """
    text = f"{error} {error.body}"
    return "free-models-per-day" in text or "free_tier_daily" in text


class KeysExhausted(RuntimeError):
    """Every key has used its daily limit for free models."""


class KeyRing:
    """The clients for every key, and which of them have used up the day."""

    def __init__(self, clients: list[openai.OpenAI]) -> None:
        self.clients = clients
        self.exhausted: set[int] = set()
        self.resets: list[int] = []  # when the limits end, as the service reported (milliseconds)

    def active(self) -> int:
        """The first key that has not reached its daily limit."""
        for number in range(len(self.clients)):
            if number not in self.exhausted:
                return number
        count = len(self.clients)
        again = ""
        if self.resets:
            when = datetime.datetime.fromtimestamp(min(self.resets) / 1000).astimezone()
            again = f" The earliest limit ends at {when:%H:%M on %d %B}."
        raise KeysExhausted(
            f"{'The' if count == 1 else f'All {count}'} OpenRouter key{'s have' if count > 1 else ' has'} "
            "used the daily limit for free models (50 requests, or 1000 once an account has "
            f"bought 10 US dollars of credit).{again}"
        )

    def mark_used_up(self, number: int, error: openai.RateLimitError) -> None:
        self.exhausted.add(number)
        reset = re.search(r"RateLimit-Reset\W+(\d{10,})", str(error.body))
        if reset:
            self.resets.append(int(reset.group(1)))


def make_clients(env_file: Path = Path(".env")) -> list[openai.OpenAI]:
    """One client per key in the settings. Empty if no key is set."""
    return [
        openai.OpenAI(base_url=BASE_URL, api_key=key, max_retries=2)
        for key in api_keys(env_file)
    ]

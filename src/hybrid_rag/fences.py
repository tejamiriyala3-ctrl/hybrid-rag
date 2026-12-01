"""Recognising ``` code blocks. Used by the readers and by the chunking strategies."""

import re

# A backtick fence has no other backtick on its line, unlike inline ```code```.
FENCE = re.compile(r"^\s*(`{3,}(?!.*`)|~{3,})")


def opening_fence(line: str) -> str | None:
    """The fence (such as ```) if this line opens a code block."""
    match = FENCE.match(line.rstrip("\r\n"))
    return match.group(1) if match else None


def closes_fence(line: str, fence: str) -> bool:
    closing = line.strip()
    return closing.startswith(fence) and set(closing) == {fence[0]}


def fence_for(code: str) -> str:
    """A backtick fence longer than any run of backticks inside the code."""
    longest = max((len(run) for run in re.findall(r"`+", code)), default=0)
    return "`" * max(3, longest + 1)

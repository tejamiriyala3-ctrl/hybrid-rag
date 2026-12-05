"""Turning an answer's [1] markers into links, safely, and a few small text helpers."""

import html
import re

_FENCE = re.compile(r"(```.*?```)", re.DOTALL)
_CODE = re.compile(r"(`[^`\n]*`)")
_GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def link_citations(text: str, sources: int) -> str:
    """Markdown in which each citation number that matches a source links to that source's card.

    `[2]` becomes `[2](#source-2)`, and `[1, 3]` becomes two links. Numbers that match no
    source, and anything inside code, are left exactly as they were.
    """

    def link(match: re.Match) -> str:
        numbers = [int(n) for n in re.split(r"\s*,\s*", match.group(1))]
        if not all(1 <= n <= sources for n in numbers):
            return match.group(0)
        return " ".join(f"[{n}](#source-{n})" for n in numbers)

    pieces = []
    for block in _FENCE.split(text):
        if block.startswith("```"):
            pieces.append(block)
            continue
        pieces.append("".join(
            part if part.startswith("`") else _GROUP.sub(link, part) for part in _CODE.split(block)
        ))
    return "".join(pieces)


def topic_title(source_file: str) -> str:
    """A readable topic from a file name: '09-probability-basics.md' becomes 'Probability basics'."""
    name = re.sub(r"\.[A-Za-z0-9]+$", "", source_file.rsplit("/", 1)[-1])
    name = re.sub(r"^\d+[-_. ]+", "", name)
    name = re.sub(r"[-_]+", " ", name).strip()
    return (name[:1].upper() + name[1:]) if name else source_file


def esc(value: object) -> str:
    """Text that is safe inside HTML. Everything that comes from documents or models goes through this."""
    return html.escape("" if value is None else str(value), quote=True)


_TICKS = re.compile(r"`([^`\n]+)`")


def inline_code(escaped: str) -> str:
    """`code` in text that has already been escaped, as a <code> element."""
    return _TICKS.sub(r"<code>\1</code>", escaped)


def shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "..."


def where(source_file: str, heading_path: str | None, page_number: int | None) -> str:
    """Where a chunk comes from, for a label."""
    parts = [source_file]
    if heading_path:
        parts.append(heading_path)
    if page_number is not None:
        parts.append(f"p. {page_number}")
    return " | ".join(parts)

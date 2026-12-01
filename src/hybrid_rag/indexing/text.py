"""What gets indexed for a chunk, and how text is split into words for keyword search."""

import re

# A word, or several joined by "." or "-": httpx.Client, Content-Type, max_connections
TERM = re.compile(r"\w+(?:[.\-]\w+)*")

# Applied in this order, each one finding smaller names inside a term.
SPLITTERS = (
    re.compile(r"[.\-]+"),  # httpx.ConnectTimeout -> httpx, ConnectTimeout
    re.compile(r"_+"),  # max_connections -> max, connections
    re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"),  # ConnectTimeout
)

# Common English words that say little about what a question is about. This is a
# general list, not tuned to any test. "no", "not" and "get" are deliberately
# left out of it, because they matter in these documents.
STOP_WORDS = frozenset("""
    a an the
    and but or if then than so because as while
    of in on at to from by for with into about over under between through
    i me my we us our you your he him his she her it its they them their
    this that these those there here
    am is are was were be been being
    do does did have has had
    can could will would shall should may might must
    what which who whom whose when where why how
""".split())


def index_text(chunk: dict) -> str:
    """The chunk with its heading path in front.

    Used for embeddings and BM25 only. The stored chunk text stays unchanged,
    so citations can still quote the document exactly.
    """
    path = chunk.get("heading_path")
    return f"{path}\n\n{chunk['text']}" if path else chunk["text"]


def _expand(term: str, level: int = 0) -> list[str]:
    """The term itself, followed by the smaller names inside it."""
    for depth in range(level, len(SPLITTERS)):
        parts = [part for part in SPLITTERS[depth].split(term) if part]
        if parts != [term]:
            return [term] + [name for part in parts for name in _expand(part, depth + 1)]
    return [term]


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping technical names both whole and in parts."""
    return [name.lower() for term in TERM.findall(text) for name in _expand(term)]


def keyword_terms(text: str) -> list[str]:
    """The words keyword search uses: tokens without the common words.

    Chunks and search questions must both go through this function.
    """
    return [word for word in tokenize(text) if word not in STOP_WORDS]

"""Semantic: cut where neighbouring sentences stop being about the same thing.

1. Break the document into sentences; each code block stays one unit, together
   with the ":" sentence that introduces it when both fit.
2. Turn every unit into an embedding (a list of numbers representing meaning).
3. Measure the distance between each unit and the next.
4. Cut at the largest distances, and whenever a chunk would become too long.
"""

import math

from ..embeddings import Embedder
from .blocks import SENTENCE_END, Block, fit, section_blocks
from .models import Document, Span


def _sentences(text: str, block: Block) -> list[Block]:
    sentences = []
    start = block.start
    for match in SENTENCE_END.finditer(text, block.start, block.end):
        sentences.append(Block(start, match.start(), False))
        start = match.end()
    if start < block.end:
        sentences.append(Block(start, block.end, False))
    return sentences


def semantic_units(document: Document, size: int) -> list[Block]:
    units: list[Block] = []
    for section in document.sections:
        for block in section_blocks(document, section, size):
            parts = [block] if block.is_code else _sentences(document.text, block)
            for part in parts:
                units.extend(fit(document.text, part, size))
    return units


def cosine_distance(a: list[float], b: list[float]) -> float:
    """0 means same direction (similar meaning); larger means less alike."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return 1.0 - dot / norms if norms else 1.0


def percentile_value(values: list[float], percentile: float) -> float:
    """The value below which `percentile` percent of the values fall."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def semantic_spans(document: Document, size: int, percentile: float, embed: Embedder) -> list[Span]:
    units = semantic_units(document, size)
    if len(units) < 2:
        return [(unit.start, unit.end) for unit in units]

    vectors = embed([document.text[unit.start : unit.end] for unit in units])
    distances = [cosine_distance(a, b) for a, b in zip(vectors, vectors[1:])]
    # "Sharp drop" is judged relative to this document, so it works with any model.
    threshold = percentile_value(distances, percentile)
    minimum = size // 4  # avoids scattering the text into tiny fragments

    spans: list[Span] = []
    start, end = units[0].start, units[0].end
    for unit, distance in zip(units[1:], distances):
        new_topic = distance > threshold and end - start >= minimum
        too_long = unit.end - start > size
        if new_topic or too_long:
            spans.append((start, end))
            start = unit.start
        end = unit.end
    spans.append((start, end))
    return spans

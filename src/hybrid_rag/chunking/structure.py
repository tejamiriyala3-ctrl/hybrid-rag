"""Structure-aware: never cross a heading; inside long sections cut between blocks."""

from .blocks import Block, fit, section_blocks
from .models import Document, Span


def _pack(pieces: list[Block], size: int) -> list[Span]:
    """Join neighbouring pieces while the result still fits in one chunk."""
    spans: list[Span] = []
    for piece in pieces:
        if spans and piece.end - spans[-1][0] <= size:
            spans[-1] = (spans[-1][0], piece.end)
        else:
            spans.append((piece.start, piece.end))
    return spans


def structure_spans(document: Document, size: int, overlap: int) -> list[Span]:
    spans: list[Span] = []
    for section in document.sections:
        if section.end - section.start <= size:
            spans.append((section.start, section.end))
            continue
        pieces = [
            piece
            for block in section_blocks(document, section, size)
            for piece in fit(document.text, block, size, overlap)
        ]
        spans.extend(_pack(pieces, size))
    return spans

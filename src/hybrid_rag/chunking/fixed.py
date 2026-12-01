"""Baseline: cut every `size` characters, ignoring what the text says."""

from .models import Document, Span


def fixed_spans(document: Document, size: int, overlap: int) -> list[Span]:
    spans: list[Span] = []
    length = len(document.text)
    start = 0
    while start < length:
        end = min(start + size, length)
        spans.append((start, end))
        if end == length:
            break
        start += size - overlap  # step back so neighbouring chunks share some text
    return spans

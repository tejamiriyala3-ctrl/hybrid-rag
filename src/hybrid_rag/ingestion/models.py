"""The data shapes passed around during ingestion."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    """What a reader returns: one section (or one PDF page) of a document."""

    text: str
    section_heading: str | None = None
    page_number: int | None = None
    heading_path: str | None = None  # the heading with its parents


@dataclass(frozen=True)
class Record:
    """A section plus the labels saying which file it came from. One JSONL line."""

    doc_id: str
    source_file: str
    section_heading: str | None
    heading_path: str | None
    page_number: int | None
    text: str

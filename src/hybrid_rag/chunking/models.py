"""The data shapes used by chunking.

Every strategy answers one question only: which (start, end) positions of the
document text become chunks. Labelling is then the same for all of them.
"""

from dataclasses import dataclass

Span = tuple[int, int]


@dataclass(frozen=True)
class SectionSpan:
    """Where one Step 1 record sits inside the document text."""

    start: int  # includes the heading line
    body_start: int  # first character after the heading line
    end: int
    section_heading: str | None
    heading_path: str | None
    page_number: int | None


@dataclass(frozen=True)
class Document:
    doc_id: str
    source_file: str
    text: str
    sections: list[SectionSpan]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # <doc_id>:<strategy>:<chunk_index>
    doc_id: str
    source_file: str
    strategy: str
    chunk_index: int
    section_heading: str | None  # heading and page where the chunk starts
    heading_path: str | None
    page_number: int | None
    start_char: int  # position in the document text
    end_char: int
    char_count: int
    text: str

"""One reader per file type. Each takes raw bytes and returns a list of Sections."""

from collections.abc import Callable

from ..models import Section
from .html_reader import read_html
from .markdown_reader import read_markdown
from .pdf_reader import read_pdf
from .text_reader import read_text

Reader = Callable[[bytes], list[Section]]

READERS: dict[str, Reader] = {
    ".md": read_markdown,
    ".markdown": read_markdown,
    ".txt": read_text,
    ".html": read_html,
    ".htm": read_html,
    ".pdf": read_pdf,
}

__all__ = ["READERS", "Reader"]

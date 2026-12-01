"""Plain text: no headings or pages, so the whole file is one section."""

from ..cleaning import clean_text, decode_text
from ..models import Section


def read_text(data: bytes) -> list[Section]:
    text = clean_text(decode_text(data))
    return [Section(text=text)] if text else []

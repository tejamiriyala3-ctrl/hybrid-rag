"""PDF: one section per page, so every record can cite a page number.

Headings are left empty on purpose: PDFs do not mark them reliably.
Image-only (scanned) pages yield no text, because OCR is out of scope.
"""

import io
import logging
import unicodedata

from pypdf import PdfReader

from ..cleaning import clean_text
from ..models import Section

logger = logging.getLogger(__name__)


def read_pdf(data: bytes) -> list[Section]:
    sections: list[Section] = []
    for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1):
        raw = page.extract_text() or ""
        # NFKC turns joined letters such as "ﬁ" back into "fi", so keyword search works.
        text = unicodedata.normalize("NFKC", raw)
        text = text.encode("utf-8", errors="replace").decode("utf-8")
        text = clean_text(text)
        if text:
            sections.append(Section(text=text, page_number=number))
        else:
            logger.warning("PDF page %d has no extractable text (scanned image?)", number)
    return sections

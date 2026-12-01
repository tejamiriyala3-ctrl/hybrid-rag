"""Helpers shared by the tests."""

import io

import pytest
from reportlab.pdfgen.canvas import Canvas


@pytest.fixture
def make_pdf():
    """Create a PDF with one page per argument (an empty string gives a blank page)."""

    def make(*pages: str) -> bytes:
        buffer = io.BytesIO()
        canvas = Canvas(buffer, invariant=True)
        for text in pages:
            if text:
                canvas.drawString(72, 720, text)
            canvas.showPage()
        canvas.save()
        return buffer.getvalue()

    return make

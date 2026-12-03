"""Helpers shared by the tests."""

import io

import pytest
from reportlab.pdfgen.canvas import Canvas

from hybrid_rag.openrouter import KEY_NAMES


@pytest.fixture(autouse=True)
def ignore_the_real_settings(monkeypatch):
    """Tests must give the same result on any computer, whatever its .env says."""
    monkeypatch.setattr("hybrid_rag.openrouter.load_dotenv", lambda *args, **kwargs: False)
    for name in ("OPENROUTER_EMBEDDING_MODEL", "ANSWER_MODELS", "MIN_RETRIEVAL_CONFIDENCE"):
        monkeypatch.delenv(name, raising=False)
    for name in KEY_NAMES:
        monkeypatch.delenv(name, raising=False)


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

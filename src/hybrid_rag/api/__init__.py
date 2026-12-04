"""Step 16: the web service (FastAPI) around the question-answering pipeline."""

from .app import create_app
from .service import Service

__all__ = ["Service", "create_app"]

"""Step 2: cut documents into chunks with one of three switchable strategies."""

from .models import Chunk
from .pipeline import STRATEGIES, ChunkingConfig, build_chunks, chunk_document

__all__ = ["STRATEGIES", "Chunk", "ChunkingConfig", "build_chunks", "chunk_document"]

"""Run a strategy over every loaded document and save the labelled chunks.

Output:  data/chunks/<strategy>.jsonl, rebuilt from data/processed/ on every run,
so chunks of replaced or removed documents never linger.
"""

from dataclasses import dataclass
from pathlib import Path

from ..embeddings import Embedder
from ..jsonl import read_jsonl, write_jsonl
from .blocks import split_blocks
from .document import build_document
from .fixed import fixed_spans
from .models import Chunk, Document, Span
from .semantic import semantic_spans
from .structure import structure_spans

STRATEGIES = ("fixed", "structure", "semantic")


@dataclass(frozen=True)
class ChunkingConfig:
    strategy: str
    size: int = 800  # maximum characters in a chunk
    overlap: int = 100  # used by "fixed", and by "structure" inside long paragraphs
    percentile: float = 80.0  # "semantic": distances above this percentile start a chunk

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy '{self.strategy}', choose from {STRATEGIES}")
        if self.size <= 0 or not 0 <= self.overlap < self.size:
            raise ValueError("size must be positive and overlap must be from 0 to size - 1")
        if not 0 <= self.percentile <= 100:
            raise ValueError("percentile must be from 0 to 100")


def _trim(text: str, start: int, end: int) -> Span:
    """Drop surrounding blank space, keeping the first line's indentation."""
    piece = text[start:end]
    end = start + len(piece.rstrip())
    leading = len(piece) - len(piece.lstrip())
    last_newline = piece.rfind("\n", 0, leading)
    return start + last_newline + 1, end


def chunk_document(
    document: Document, config: ChunkingConfig, embed: Embedder | None = None
) -> list[Chunk]:
    if config.strategy == "fixed":
        spans = fixed_spans(document, config.size, config.overlap)
    elif config.strategy == "structure":
        spans = structure_spans(document, config.size, config.overlap)
    elif embed is None:
        raise ValueError("the semantic strategy needs an embedding function")
    else:
        spans = semantic_spans(document, config.size, config.percentile, embed)

    chunks: list[Chunk] = []
    for span in spans:
        start, end = _trim(document.text, *span)
        if end <= start:
            continue
        section = next(s for s in reversed(document.sections) if s.start <= start)
        index = len(chunks)
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}:{config.strategy}:{index}",
                doc_id=document.doc_id,
                source_file=document.source_file,
                strategy=config.strategy,
                chunk_index=index,
                section_heading=section.section_heading,
                heading_path=section.heading_path,
                page_number=section.page_number,
                start_char=start,
                end_char=end,
                char_count=end - start,
                text=document.text[start:end],
            )
        )
    return chunks


def load_documents(data_dir: Path) -> list[Document]:
    paths = (data_dir / "processed").glob("*.jsonl")
    documents = [build_document(read_jsonl(path)) for path in paths]
    return sorted(documents, key=lambda d: d.source_file)


def build_chunks(
    data_dir: Path, config: ChunkingConfig, embed: Embedder | None = None
) -> list[Chunk]:
    documents = load_documents(data_dir)
    if not documents:
        raise FileNotFoundError(f"no loaded documents in {data_dir / 'processed'}")
    chunks = [c for document in documents for c in chunk_document(document, config, embed)]
    # Written only after every document succeeded, so a failed run changes nothing.
    write_jsonl(data_dir / "chunks" / f"{config.strategy}.jsonl", chunks)
    return chunks


def count_split_code_blocks(documents: list[Document], chunks: list[Chunk]) -> tuple[int, int]:
    """(code blocks not held whole by any single chunk, all code blocks)."""
    split = total = 0
    for document in documents:
        spans = [(c.start_char, c.end_char) for c in chunks if c.doc_id == document.doc_id]
        for section in document.sections:
            for block in split_blocks(document.text, section.body_start, section.end):
                if block.is_code:
                    total += 1
                    split += not any(s <= block.start and block.end <= e for s, e in spans)
    return split, total

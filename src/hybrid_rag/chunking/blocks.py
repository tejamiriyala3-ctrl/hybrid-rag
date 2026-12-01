"""Blocks are the natural units of a document: code blocks and paragraphs."""

import re
from dataclasses import dataclass, replace

from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..fences import closes_fence, opening_fence
from .models import Document, SectionSpan

# Try to cut at a blank line, then a line break, a sentence end, a space, anywhere.
PROSE_SEPARATORS = [r"\n\n", r"\n", r"(?<=[.!?]) ", " ", ""]
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Block:
    start: int
    end: int
    is_code: bool


def split_blocks(text: str, start: int, end: int) -> list[Block]:
    """Find the code blocks and paragraphs between two positions."""
    blocks: list[Block] = []
    fence: str | None = None
    open_start: int | None = None  # start of the block being collected
    last_end = start
    position = start
    for line in text[start:end].splitlines(keepends=True):
        line_start, position = position, position + len(line)
        line_end = line_start + len(line.rstrip("\r\n"))
        if fence:
            last_end = line_end
            if closes_fence(line, fence):
                blocks.append(Block(open_start, line_end, True))
                fence, open_start = None, None
        elif opened := opening_fence(line):
            if open_start is not None:
                blocks.append(Block(open_start, last_end, False))
            fence, open_start, last_end = opened, line_start, line_end
        elif line.strip():
            if open_start is None:
                open_start = line_start
            last_end = line_end
        elif open_start is not None:  # a blank line ends the paragraph
            blocks.append(Block(open_start, last_end, False))
            open_start = None
    if open_start is not None:
        blocks.append(Block(open_start, last_end, fence is not None))
    return blocks


def _keep_lead_ins(text: str, blocks: list[Block], size: int) -> list[Block]:
    """Join a sentence ending in ":" to the code block after it, if both fit in a chunk."""
    result: list[Block] = []
    for block in blocks:
        before = result[-1] if result else None
        if (
            block.is_code
            and before
            and not before.is_code
            and text[before.start : before.end].rstrip().endswith(":")
        ):
            sentence = before.start  # where the last sentence of that paragraph begins
            for match in SENTENCE_END.finditer(text, before.start, before.end):
                sentence = match.end()
            if block.end - sentence <= size:
                result.pop()
                if sentence > before.start:  # the earlier sentences stay a paragraph
                    end = before.start + len(text[before.start : sentence].rstrip())
                    result.append(Block(before.start, end, False))
                result.append(Block(sentence, block.end, True))  # now kept whole
                continue
        result.append(block)
    return result


def section_blocks(document: Document, section: SectionSpan, size: int) -> list[Block]:
    """The blocks of one section, with its heading attached to the first of them."""
    blocks = split_blocks(document.text, section.body_start, section.end)
    if blocks:  # otherwise a heading could end up alone in its own chunk
        blocks[0] = replace(blocks[0], start=section.start)
    return _keep_lead_ins(document.text, blocks, size)


def _split_code(text: str, block: Block, size: int) -> list[Block]:
    """Cut an oversized code block between lines (inside a line only if unavoidable)."""
    pieces: list[Block] = []
    piece_start = position = block.start
    for line in text[block.start : block.end].splitlines(keepends=True):
        line_end = position + len(line.rstrip("\r\n"))
        if line_end - piece_start > size and position > piece_start:
            pieces.append(Block(piece_start, position, True))
            piece_start = position
        while line_end - piece_start > size:  # one single line longer than a chunk
            pieces.append(Block(piece_start, piece_start + size, True))
            piece_start += size
        position += len(line)
    if piece_start < block.end:
        pieces.append(Block(piece_start, block.end, True))
    return pieces


def _split_prose(text: str, block: Block, size: int, overlap: int) -> list[Block]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=PROSE_SEPARATORS,
        is_separator_regex=True,
        add_start_index=True,
    )
    pieces = []
    for part in splitter.create_documents([text[block.start : block.end]]):
        offset = part.metadata["start_index"]
        if offset < 0:
            raise ValueError("the text splitter could not locate one of its pieces")
        start = block.start + offset
        pieces.append(Block(start, start + len(part.page_content), False))
    return pieces


def fit(text: str, block: Block, size: int, overlap: int = 0) -> list[Block]:
    """Return the block unchanged if it fits in a chunk, otherwise cut it up."""
    if block.end - block.start <= size:
        return [block]
    if block.is_code:
        return _split_code(text, block, size)
    return _split_prose(text, block, size, overlap)

"""Do the three chunking strategies cut where they should and label correctly?"""

import pytest

from hybrid_rag.chunking import STRATEGIES, ChunkingConfig, build_chunks, chunk_document
from hybrid_rag.chunking.blocks import split_blocks
from hybrid_rag.chunking.document import build_document
from hybrid_rag.ingestion import ingest_path
from hybrid_rag.jsonl import read_jsonl

CODE = "```python\n" + "\n".join(f"    value_{i} = {i}" for i in range(8)) + "\n```"
CATS = " ".join(f"The cat naps on mat number {i}." for i in range(6))
ROCKETS = " ".join(f"A rocket burns fuel in stage {i}." for i in range(6))


def record(text, heading=None, path=None, page=None):
    return {
        "doc_id": "abc", "source_file": "doc.md", "section_heading": heading,
        "heading_path": path, "page_number": page, "text": text,
    }


@pytest.fixture
def document():
    return build_document([
        record("Short intro.", "Intro", "Guide > Intro"),
        record(f"{CATS}\n\n{CODE}\n\n{ROCKETS}", "Details", "Guide > Details"),
    ])


def fake_embed(texts):
    """Stands in for a real model: one direction for cat text, another for the rest."""
    return [[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts]


def chunks_for(document, strategy, **settings):
    config = ChunkingConfig(strategy, **{"size": 250, "overlap": 50, **settings})
    return chunk_document(document, config, fake_embed)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_chunks_are_exact_labelled_slices_that_lose_nothing(document, strategy):
    chunks = chunks_for(document, strategy)
    covered = set()
    for index, chunk in enumerate(chunks):
        assert chunk.text == document.text[chunk.start_char : chunk.end_char]
        assert chunk.char_count == len(chunk.text) <= 250
        assert (chunk.strategy, chunk.chunk_index) == (strategy, index)
        assert chunk.chunk_id == f"abc:{strategy}:{index}"
        covered.update(range(chunk.start_char, chunk.end_char))
    assert all(i in covered for i, character in enumerate(document.text) if not character.isspace())


def test_fixed_chunks_have_the_requested_size_and_overlap():
    document = build_document([record("x" * 1000)])
    chunks = chunks_for(document, "fixed", size=400, overlap=100)
    assert [(c.start_char, c.end_char) for c in chunks] == [(0, 400), (300, 700), (600, 1000)]


@pytest.mark.parametrize("strategy", ["structure", "semantic"])
def test_code_block_that_fits_stays_whole(document, strategy):
    assert sum(CODE in chunk.text for chunk in chunks_for(document, strategy)) == 1


@pytest.mark.parametrize("strategy", ["structure", "semantic"])
def test_lead_in_sentence_stays_with_its_code_block(strategy):
    lead = "Use these settings:"
    document = build_document([record(f"{CATS} {lead}\n\n{CODE}")])
    texts = [c.text for c in chunks_for(document, strategy, overlap=0)]
    assert sum(f"{lead}\n\n{CODE}" in text for text in texts) == 1


@pytest.mark.parametrize("strategy", ["structure", "semantic"])
def test_lead_in_too_big_to_join_still_leaves_the_code_whole(strategy):
    lead = "Use these settings:"
    size = len(CODE) + 5  # room for the code, not for the sentence as well
    document = build_document([record(f"{lead}\n\n{CODE}")])
    texts = [c.text for c in chunks_for(document, strategy, size=size, overlap=0)]
    assert texts == [lead, CODE]


def test_fixed_baseline_does_cut_through_code(document):
    assert not any(CODE in c.text for c in chunks_for(document, "fixed", size=100, overlap=0))


@pytest.mark.parametrize("strategy", ["structure", "semantic"])
def test_oversized_code_block_is_cut_between_lines(strategy):
    document = build_document([record(CODE)])
    chunks = chunks_for(document, strategy, size=80, overlap=0)
    lines = [line for chunk in chunks for line in chunk.text.split("\n")]
    assert len(chunks) > 1 and lines == CODE.split("\n")  # no line broken, indentation kept


def test_structure_never_crosses_a_heading_and_keeps_the_path(document):
    chunks = chunks_for(document, "structure")
    assert chunks[0].text == "Intro\nShort intro."
    assert chunks[0].heading_path == "Guide > Intro"
    assert chunks[1].text.startswith("Details\n")
    assert all(c.heading_path == "Guide > Details" for c in chunks[1:])


def test_heading_is_not_left_alone_before_a_large_code_block():
    document = build_document([record(CODE, "Example", "Example")])
    first = chunks_for(document, "structure", size=120, overlap=0)[0]
    assert first.text.startswith("Example\n```python\n    value_0")


def test_semantic_cuts_where_the_topic_changes():
    document = build_document([record(f"{CATS} {ROCKETS}")])
    # size=600 allows a cut after 150 characters (a quarter of the size)
    chunks = chunks_for(document, "semantic", size=600, percentile=80)
    assert [c.text for c in chunks] == [CATS, ROCKETS]


def test_chunk_takes_the_page_where_it_starts():
    document = build_document([record("a " * 100, page=1), record("b " * 100, page=2)])
    chunks = chunks_for(document, "fixed", size=150, overlap=0)
    assert [c.page_number for c in chunks] == [1, 1, 2]


def test_blocks_separate_code_from_paragraphs():
    text = f"One.\nStill one.\n\nTwo:\n{CODE}\nThree."
    blocks = split_blocks(text, 0, len(text))
    assert [text[b.start : b.end] for b in blocks] == ["One.\nStill one.", "Two:", CODE, "Three."]
    assert [b.is_code for b in blocks] == [False, False, True, False]


@pytest.mark.parametrize(
    "settings",
    [{"strategy": "magic"}, {"strategy": "fixed", "overlap": 800}, {"strategy": "fixed", "size": 0}],
)
def test_invalid_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        ChunkingConfig(**settings)


def test_each_strategy_is_saved_separately_and_rebuilt_cleanly(tmp_path):
    source, data = tmp_path / "guide.md", tmp_path / "data"
    source.write_text("# Title\n\nOld words.")
    ingest_path(source, data)
    for strategy in STRATEGIES:
        build_chunks(data, ChunkingConfig(strategy), fake_embed)

    source.write_text("# Title\n\nNew words.")
    ingest_path(source, data)
    build_chunks(data, ChunkingConfig("fixed"))

    assert sorted(p.name for p in (data / "chunks").iterdir()) == [
        "fixed.jsonl", "semantic.jsonl", "structure.jsonl",
    ]
    (only,) = read_jsonl(data / "chunks" / "fixed.jsonl")
    assert only["text"] == "Title\nNew words."

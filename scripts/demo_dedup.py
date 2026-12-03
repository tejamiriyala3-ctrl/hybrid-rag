"""Show duplicate removal on real embeddings, without touching data/'s indexes.

Run:  .venv/bin/python scripts/demo_dedup.py [document.pdf]

Takes the start of one of your documents (by default the second ML PDF in
documents/), makes a renamed copy with a few small rewordings, puts both into a
temporary folder, then loads, chunks and indexes them. It calls the embedding API
(a handful of free requests, fewer when the text was embedded before) and deletes
the folder afterwards.
"""

import re
import sys
import tempfile
from pathlib import Path

from hybrid_rag.chunking import STRATEGIES, ChunkingConfig, build_chunks
from hybrid_rag.chunking.pipeline import load_documents
from hybrid_rag.embeddings import CachedEmbedder, EmbeddingError, OpenRouterEmbedder, cache_path
from hybrid_rag.indexing import build_index, check_index, load_indexes, read_chunks
from hybrid_rag.ingestion import ingest_path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "documents" / "ml-notes-part2.pdf"
PAGE_NAME = "page.md"
COPY_NAME = "page_copy.md"  # sorts after the original, so the original is kept
SAMPLE = 4000  # characters of the document that are used

# Small rewordings, as when someone revises a copied page. Whole words only; the rest is unchanged.
CANDIDATES = [
    ("because", "since"), ("also", "additionally"), ("important", "key"), ("example", "instance"),
    ("use", "apply"), ("shows", "demonstrates"), ("whole", "entire"), ("simple", "basic"),
    ("big", "large"), ("many", "several"), ("goal", "aim"), ("helps", "assists"),
]


def reword(text: str) -> tuple[str, int]:
    """The text with some whole words swapped, and how many different words were swapped."""
    swapped = 0
    for old, new in CANDIDATES:
        text, count = re.subn(rf"\b{old}\b", new, text)
        swapped += bool(count)
    return text, swapped


def main() -> int:
    source_document = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    try:
        embedder = CachedEmbedder(
            OpenRouterEmbedder(env_file=ROOT / ".env"), cache_path(ROOT / "data")
        )
        with tempfile.TemporaryDirectory() as folder:
            scratch, source, data = (Path(folder) / name for name in ("scratch", "source", "data"))
            source.mkdir()
            ingest_path(source_document, scratch)  # only to read its text
            documents = load_documents(scratch)
            if not documents:
                print(f"error: nothing could be read from {source_document}", file=sys.stderr)
                return 1
            original = documents[0].text[:SAMPLE]
            edited, swapped = reword(original)
            if swapped < 3:
                print("error: this text has too few of the words the demo rewords", file=sys.stderr)
                return 1
            (source / PAGE_NAME).write_text(original, encoding="utf-8")
            (source / COPY_NAME).write_text(edited, encoding="utf-8")
            ingest_path(source, data)

            print(f"{PAGE_NAME} and an edited copy with {swapped} words reworded")
            for strategy in STRATEGIES:
                build_chunks(data, ChunkingConfig(strategy), embedder)
                findings = build_index(data, strategy, embedder, embedder.model)
                chunks = read_chunks(data, strategy)
                of_copy = sum(c["source_file"] == COPY_NAME for c in chunks)
                skipped = sum(f.skipped for f in findings)
                print(
                    f"\n{strategy}: {len(chunks) - of_copy} original + {of_copy} copied chunks, "
                    f"{skipped} skipped, {load_indexes(data, strategy).collection.count()} indexed, "
                    f"in sync: {'no' if check_index(data, strategy) else 'yes'}"
                )
                for chunk in chunks:
                    if chunk["source_file"] != COPY_NAME:
                        continue
                    found = next((f for f in findings if f.chunk_id == chunk["chunk_id"]), None)
                    if found is None:
                        print(f"  copy #{chunk['chunk_index']}: kept, nothing at 0.90 or above")
                    else:
                        print(
                            f"  copy #{chunk['chunk_index']}: "
                            f"{'SKIPPED' if found.skipped else 'kept'} ({found.reason}, "
                            f"{found.similarity:.3f} with {found.match_file} #{found.match_index})"
                        )
    except EmbeddingError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"\nembeddings: {embedder.model}, {embedder.sent} texts sent, {embedder.reused} from the saved copy")
    return 0


if __name__ == "__main__":
    sys.exit(main())

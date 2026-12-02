"""Show duplicate removal on real embeddings, without touching data/.

Run:  .venv/bin/python scripts/demo_dedup.py

Puts one sample page and a renamed, lightly edited copy of it into a temporary
folder, then loads, chunks and indexes both. It calls the embedding API (well
under a cent) and deletes the folder afterwards.
"""

import sys
import tempfile
from pathlib import Path

from hybrid_rag.chunking import STRATEGIES, ChunkingConfig, build_chunks
from hybrid_rag.embeddings import CachedEmbedder, EmbeddingError, OpenRouterEmbedder, cache_path
from hybrid_rag.indexing import build_index, check_index, load_indexes, read_chunks
from hybrid_rag.ingestion import ingest_path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "sample_corpus" / "docs" / "advanced" / "event-hooks.md"
COPY_NAME = "event-hooks_copy.md"  # sorts after the original, so the original is kept

# Small rewordings, as when someone revises a copied page. The rest is unchanged.
EDITS = [
    ("allows you to register", "lets you register"),
    ("There are currently two event hooks:", "At the moment there are two event hooks:"),
    ("The hooks are also allowed to modify", "Hooks may also change"),
]


def main() -> int:
    original = PAGE.read_text(encoding="utf-8")
    edited = original
    for old, new in EDITS:
        if old not in edited:
            print(f"error: the sample page no longer contains '{old}'", file=sys.stderr)
            return 1
        edited = edited.replace(old, new)

    try:
        embedder = CachedEmbedder(
            OpenRouterEmbedder(env_file=ROOT / ".env"), cache_path(ROOT / "data")
        )
        with tempfile.TemporaryDirectory() as folder:
            source, data = Path(folder) / "source", Path(folder) / "data"
            source.mkdir()
            (source / PAGE.name).write_text(original, encoding="utf-8")
            (source / COPY_NAME).write_text(edited, encoding="utf-8")
            ingest_path(source, data)

            print(f"{PAGE.name} and an edited copy with {len(EDITS)} small rewordings")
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

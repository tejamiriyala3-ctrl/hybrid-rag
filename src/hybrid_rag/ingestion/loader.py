"""Load files: fingerprint, keep the original, extract text, save the records.

Loading a changed file under the same name replaces the older version.

Layout under the data folder:
    raw/<doc_id>/<source_file>    untouched copy of the original
    processed/<doc_id>.jsonl      one record per line
"""

import hashlib
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

from ..jsonl import write_jsonl
from .models import Record
from .readers import READERS


@dataclass(frozen=True)
class IngestResult:
    source_file: str
    status: str  # loaded | duplicate | empty | unsupported | failed
    doc_id: str | None = None
    records: int = 0
    detail: str = ""
    replaced: int = 0  # older versions of this file that were removed


def make_doc_id(data: bytes) -> str:
    """A fingerprint of the file's contents: same bytes, same ID, whatever the name."""
    return hashlib.sha256(data).hexdigest()[:16]


def _process(data: bytes, source_file: str, doc_id: str, processed: Path) -> IngestResult:
    reader = READERS[Path(source_file).suffix.lower()]
    records = [
        Record(
            doc_id=doc_id,
            source_file=source_file,
            section_heading=section.section_heading,
            heading_path=section.heading_path,
            page_number=section.page_number,
            text=section.text,
        )
        for section in reader(data)
    ]
    if not records:
        processed.unlink(missing_ok=True)
        return IngestResult(source_file, "empty", doc_id, detail="no text found")
    write_jsonl(processed, records)
    return IngestResult(source_file, "loaded", doc_id, len(records))


def _remove_older_versions(data_dir: Path, source_file: str, keep: str) -> int:
    """Delete stored copies of this file name whose contents differ from the current one."""
    removed = 0
    for folder in (data_dir / "raw").glob("*"):
        if folder.name != keep and (folder / source_file).is_file():
            (data_dir / "processed" / f"{folder.name}.jsonl").unlink(missing_ok=True)
            shutil.rmtree(folder)
            removed += 1
    return removed


def ingest_file(path: Path, source_file: str, data_dir: Path) -> IngestResult:
    suffix = path.suffix.lower()
    if suffix not in READERS:
        return IngestResult(source_file, "unsupported", detail=f"file type '{suffix}'")
    try:
        data = path.read_bytes()
        doc_id = make_doc_id(data)
        processed = data_dir / "processed" / f"{doc_id}.jsonl"
        if processed.exists():
            result = IngestResult(source_file, "duplicate", doc_id, detail="already loaded")
        else:
            raw_folder = data_dir / "raw" / doc_id
            is_new = not raw_folder.exists()
            try:
                if is_new:
                    raw_copy = raw_folder / source_file
                    raw_copy.parent.mkdir(parents=True, exist_ok=True)
                    raw_copy.write_bytes(data)
                result = _process(data, source_file, doc_id, processed)
            except Exception:
                if is_new:  # keep no trace of a version that could not be read
                    shutil.rmtree(raw_folder, ignore_errors=True)
                raise
        # Reached only on success, so a broken new version never removes a good old one.
        return replace(result, replaced=_remove_older_versions(data_dir, source_file, doc_id))
    except Exception as error:  # one broken file must not stop the others
        return IngestResult(source_file, "failed", detail=f"{type(error).__name__}: {error}")


def ingest_path(input_path: Path, data_dir: Path) -> list[IngestResult]:
    """Load a single file, or every file inside a folder (hidden files are skipped)."""
    if input_path.is_file():
        return [ingest_file(input_path, input_path.name, data_dir)]
    if not input_path.is_dir():
        raise FileNotFoundError(f"No such file or folder: {input_path}")

    results = []
    for path in sorted(input_path.rglob("*")):
        relative = path.relative_to(input_path)
        if path.is_file() and not any(part.startswith(".") for part in relative.parts):
            results.append(ingest_file(path, relative.as_posix(), data_dir))
    return results


def reprocess(data_dir: Path) -> list[IngestResult]:
    """Rebuild every processed file from the stored originals (no re-upload needed)."""
    results = []
    for folder in sorted((data_dir / "raw").glob("*")):
        for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.name != ".DS_Store"):
            source_file = path.relative_to(folder).as_posix()
            processed = data_dir / "processed" / f"{folder.name}.jsonl"
            try:
                results.append(_process(path.read_bytes(), source_file, folder.name, processed))
            except Exception as error:
                detail = f"{type(error).__name__}: {error}"
                results.append(IngestResult(source_file, "failed", folder.name, detail=detail))
    return results

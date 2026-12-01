"""Does the loader store originals, write records and avoid duplicates?"""

import json

import pytest

from hybrid_rag.ingestion import ingest_path, reprocess


@pytest.fixture
def docs(tmp_path, make_pdf):
    folder = tmp_path / "docs"
    (folder / "advanced").mkdir(parents=True)
    (folder / "guide.md").write_text("# Title\n\nMarkdown body.")
    (folder / "notes.txt").write_text("Text body.")
    (folder / "advanced" / "page.html").write_text("<h1>Head</h1><p>HTML body.</p>")
    (folder / "manual.pdf").write_bytes(make_pdf("PDF body."))
    return folder


def read_records(data_dir):
    return [
        json.loads(line)
        for path in sorted((data_dir / "processed").glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_loads_all_four_formats_with_labels(docs, tmp_path):
    results = ingest_path(docs, tmp_path / "data")
    assert [r.status for r in results] == ["loaded"] * 4

    records = {r["source_file"]: r for r in read_records(tmp_path / "data")}
    assert set(records) == {"guide.md", "notes.txt", "advanced/page.html", "manual.pdf"}
    assert records["guide.md"]["section_heading"] == "Title"
    assert records["manual.pdf"]["page_number"] == 1
    assert set(records["notes.txt"]) == {
        "doc_id", "source_file", "section_heading", "heading_path", "page_number", "text",
    }


def test_keeps_an_untouched_copy_of_each_original(docs, tmp_path):
    for result in ingest_path(docs, tmp_path / "data"):
        copy = tmp_path / "data" / "raw" / result.doc_id / result.source_file
        assert copy.read_bytes() == (docs / result.source_file).read_bytes()


def test_same_content_is_never_loaded_twice(docs, tmp_path):
    ingest_path(docs, tmp_path / "data")
    (docs / "renamed-copy.md").write_bytes((docs / "guide.md").read_bytes())

    again = ingest_path(docs, tmp_path / "data")
    assert [r.status for r in again] == ["duplicate"] * 5
    assert len(read_records(tmp_path / "data")) == 4


def test_edited_file_replaces_the_old_version(docs, tmp_path):
    data_dir = tmp_path / "data"
    ingest_path(docs, data_dir)
    (docs / "guide.md").write_text("# Title\n\nEdited body.")

    results = {r.source_file: r for r in ingest_path(docs, data_dir)}
    assert (results["guide.md"].status, results["guide.md"].replaced) == ("loaded", 1)
    assert sum(r.replaced for r in results.values()) == 1
    texts = [r["text"] for r in read_records(data_dir) if r["source_file"] == "guide.md"]
    assert texts == ["Edited body."]
    assert len(list((data_dir / "raw").iterdir())) == 4
    reprocess(data_dir)  # the old version must not come back
    assert len(read_records(data_dir)) == 4


def test_broken_new_version_keeps_the_old_one(docs, tmp_path):
    data_dir = tmp_path / "data"
    ingest_path(docs, data_dir)
    before = read_records(data_dir)
    (docs / "manual.pdf").write_bytes(b"damaged")

    status = {r.source_file: r.status for r in ingest_path(docs, data_dir)}
    assert status["manual.pdf"] == "failed"
    assert read_records(data_dir) == before
    assert len(list((data_dir / "raw").iterdir())) == 4


def test_one_broken_file_does_not_stop_the_rest(docs, tmp_path):
    (docs / "broken.pdf").write_bytes(b"this is not a pdf")
    (docs / "image.png").write_bytes(b"png")
    (docs / "empty.txt").write_bytes(b"")
    (docs / ".hidden.md").write_text("ignored")

    status = {r.source_file: r.status for r in ingest_path(docs, tmp_path / "data")}
    assert status["broken.pdf"] == "failed"
    assert status["image.png"] == "unsupported"
    assert status["empty.txt"] == "empty"
    assert ".hidden.md" not in status
    assert list(status.values()).count("loaded") == 4


def test_reprocess_rebuilds_records_from_originals(docs, tmp_path):
    data_dir = tmp_path / "data"
    ingest_path(docs, data_dir)
    before = read_records(data_dir)
    for path in (data_dir / "processed").iterdir():
        path.unlink()

    results = reprocess(data_dir)
    assert [r.status for r in results] == ["loaded"] * 4
    assert read_records(data_dir) == before

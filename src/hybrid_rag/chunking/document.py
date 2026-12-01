"""Put a document back together from its Step 1 records, remembering positions."""

from .models import Document, SectionSpan

SEPARATOR = "\n\n"


def build_document(records: list[dict]) -> Document:
    pieces: list[str] = []
    sections: list[SectionSpan] = []
    position = 0
    for record in records:
        if pieces:
            position += len(SEPARATOR)
        heading = record["section_heading"]
        heading_line = f"{heading}\n" if heading else ""  # headings stay searchable
        piece = heading_line + record["text"]
        sections.append(
            SectionSpan(
                start=position,
                body_start=position + len(heading_line),
                end=position + len(piece),
                section_heading=heading,
                heading_path=record.get("heading_path"),
                page_number=record["page_number"],
            )
        )
        pieces.append(piece)
        position += len(piece)
    first = records[0]
    return Document(first["doc_id"], first["source_file"], SEPARATOR.join(pieces), sections)

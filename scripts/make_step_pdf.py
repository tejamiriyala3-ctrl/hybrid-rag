"""Rebuild the learning log PDF:  python scripts/make_step_pdf.py learning_log/learning_log.md

All steps live in that one file. Add each new step under its own "## Step N" heading.

Understands a small part of Markdown: # headings, paragraphs, bullet and numbered
lists, tables, ``` code blocks, **bold** and `inline code`.
"""

import html
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
)

STYLES = getSampleStyleSheet()
LIST_ITEM = re.compile(r"^(-|\d+\.) (.*)$")


def inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def table(rows: list[str], width: float) -> Table:
    cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in rows]
    cells.pop(1)  # the |---|---| line under the header
    body = [[Paragraph(inline(c), STYLES["BodyText"]) for c in row] for row in cells]
    columns = len(cells[0])
    result = Table(body, colWidths=[width / columns] * columns, repeatRows=1)
    result.setStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ])
    return result


def convert(source: str, width: float) -> list:
    story, lines, i = [], source.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith("```"))
            code = "\n".join(lines[i + 1 : end])
            story += [Preformatted(code, STYLES["Code"], maxLineLength=80), Spacer(1, 8)]
            i = end + 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            story += [table(rows, width), Spacer(1, 8)]
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            style = STYLES["Title" if level == 1 else f"Heading{level}"]
            if line.startswith("## Step ") and not line.startswith("## Step 1:"):
                story.append(PageBreak())  # each step starts on a new page
            story.append(Paragraph(inline(line.lstrip("# ")), style))
            i += 1
        elif match := LIST_ITEM.match(line):
            marker = "•" if match.group(1) == "-" else match.group(1)
            story.append(Paragraph(inline(match.group(2)), STYLES["Bullet"], bulletText=marker))
            i += 1
        elif line.strip():
            story.append(Paragraph(inline(line), STYLES["BodyText"]))
            i += 1
        else:
            i += 1
    return story


def main() -> None:
    source = Path(sys.argv[1])
    target = source.with_suffix(".pdf")
    document = SimpleDocTemplate(str(target), title=source.stem)
    document.build(convert(source.read_text(encoding="utf-8"), document.width))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()

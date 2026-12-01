"""Markdown: split on `#` headings and remove markup that adds noise to search.

Code blocks are copied exactly. Only the surrounding prose is cleaned.
Underlined ("setext") headings are not recognised, only `#` headings.
"""

import html
import re

from ...fences import closes_fence, opening_fence
from ..cleaning import clean_text, decode_text
from ..headings import HeadingTrail
from ..models import Section

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)$")
HORIZONTAL_RULE = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
# MkDocs call-out boxes:  !!! note   or   !!! warning "Title"
ADMONITION = re.compile(r'^\s*(?:!!!|\?\?\?\+?)\s+([\w-]+)(?:\s+"(.*)")?\s*$')

INLINE_CODE = re.compile(r"(`+)(.+?)(?<!`)\1(?!`)")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
IMAGE = re.compile(r"!\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)")
LINK = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\((?:[^()]|\([^()]*\))*\)")
LINK_DEFINITION = re.compile(r"^ {0,3}\[[^\]]+\]:[ \t]+\S+.*$", re.MULTILINE)
# Only well-known tag names, so text such as <Response [200 OK]> survives.
HTML_TAG = re.compile(
    r"</?(?:a|b|br|center|code|details|div|em|figcaption|figure|h[1-6]|i|img|kbd|li|ol|p|"
    r"picture|pre|source|span|strong|sub|summary|sup|table|tbody|td|th|thead|tr|ul|video)"
    r"(?=[\s/>])[^<>]*>",
    re.IGNORECASE,
)


def _clean_prose(text: str) -> str:
    """Remove links, images and HTML from text that is not inside a code block."""
    # Set inline code aside so that nothing inside backticks gets edited.
    saved: list[str] = []

    def set_aside(match: re.Match) -> str:
        saved.append(match.group(0))
        return f"\x00{len(saved) - 1}\x00"

    text = INLINE_CODE.sub(set_aside, text)
    text = COMMENT.sub("", text)
    text = IMAGE.sub(r"\1", text)  # keep the image description
    text = LINK.sub(r"\1", text)  # keep the link text, drop the URL
    text = LINK_DEFINITION.sub("", text)
    text = HTML_TAG.sub("", text)
    text = html.unescape(text)
    return re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m.group(1))], text)


def _clean_heading(raw: str) -> str | None:
    text = re.sub(r"\s*\{\s*[#.][^}]*\}\s*$", "", raw)  # anchor such as { #setup }
    text = re.sub(r"\s+#+\s*$", "", text)  # closing hashes
    text = _clean_prose(text).replace("`", "").replace("**", "").strip()
    return text or None


def _without_front_matter(lines: list[str]) -> list[str]:
    """Drop the settings block some sites put between `---` lines at the top."""
    if lines and lines[0].strip() == "---":
        for end in range(1, len(lines)):
            if lines[end].strip() == "---":
                block = lines[1:end]
                if any(re.match(r"^[\w-]+:", line) for line in block):
                    return lines[end + 1 :]
                break
    return lines


def read_markdown(data: bytes) -> list[Section]:
    sections: list[Section] = []
    headings = HeadingTrail()
    parts: list[str] = []  # finished text of the current section
    prose: list[str] = []  # prose lines still waiting to be cleaned
    fence: str | None = None  # the ``` that opened the current code block
    in_directive = False

    def flush_prose() -> None:
        if prose:
            parts.append(_clean_prose("\n".join(prose)))
            prose.clear()

    def close_section() -> None:
        flush_prose()
        text = clean_text("\n".join(parts))
        if text:
            sections.append(
                Section(text=text, section_heading=headings.title, heading_path=headings.path)
            )
        parts.clear()

    for line in _without_front_matter(decode_text(data).splitlines()):
        if fence:  # inside a code block: keep the line exactly
            parts.append(line)
            if closes_fence(line, fence):
                fence = None
            continue

        # "::: package.name" tells the docs website to insert API text from the source
        # code. The Markdown file holds no actual content there, so skip it together
        # with its indented options.
        if in_directive:
            if not line.strip() or line[0] in " \t":
                continue
            in_directive = False
        if line.startswith(":::"):
            in_directive = True
            prose.append("")
            continue

        if opened := opening_fence(line):
            flush_prose()
            fence = opened
            parts.append(line)
        elif match := HEADING.match(line):
            close_section()
            headings.enter(len(match.group(1)), _clean_heading(match.group(2)))
        elif HORIZONTAL_RULE.match(line):
            continue
        elif match := ADMONITION.match(line):
            label = match.group(2) or match.group(1).capitalize()
            prose.append(f"{label}:")
        else:
            prose.append(line)

    close_section()
    return sections

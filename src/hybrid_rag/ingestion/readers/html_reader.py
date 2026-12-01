"""HTML: keep the main content, drop menus and scripts, split on h1-h6."""

from bs4 import BeautifulSoup, NavigableString, Tag
from bs4.element import PreformattedString

from ...fences import fence_for
from ..cleaning import clean_text
from ..headings import HeadingTrail
from ..models import Section

HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
# Page parts that are not documentation content.
CLUTTER = ["aside", "button", "footer", "nav", "noscript", "script", "style", "svg", "template"]
# Tags that start a new line. All others (a, code, em, span, ...) stay on the same line.
BLOCKS = {
    "address", "article", "blockquote", "body", "caption", "dd", "details", "div", "dl",
    "dt", "fieldset", "figcaption", "figure", "form", "header", "hr", "li", "main", "ol",
    "p", "section", "summary", "table", "tbody", "tfoot", "thead", "tr", "ul",
}


class _Collector:
    """Walks the page top to bottom, starting a new section at every heading."""

    def __init__(self) -> None:
        self.sections: list[Section] = []
        self.headings = HeadingTrail()
        self.lines: list[str] = []
        self.inline: list[str] = []  # pieces of the line being built

    def end_line(self) -> None:
        line = " ".join("".join(self.inline).split())  # collapse runs of whitespace
        if line:
            self.lines.append(line)
        self.inline.clear()

    def end_section(self) -> None:
        self.end_line()
        text = clean_text("\n".join(self.lines))
        if text:
            self.sections.append(
                Section(
                    text=text,
                    section_heading=self.headings.title,
                    heading_path=self.headings.path,
                )
            )
        self.lines.clear()

    def walk(self, node: Tag) -> None:
        for child in node.children:
            if isinstance(child, PreformattedString):  # comments, doctype and similar
                continue
            if isinstance(child, NavigableString):
                self.inline.append(str(child))
            elif child.name in HEADINGS:
                self.end_section()
                title = " ".join(child.get_text().split()) or None
                self.headings.enter(int(child.name[1]), title)
            elif child.name == "pre":  # code: keep indentation and mark it with ```
                self.end_line()
                code = child.get_text().strip("\n")
                if code.strip():
                    fence = fence_for(code)
                    self.lines += [fence, code, fence]
            elif child.name == "br":
                self.end_line()
            elif child.name in ("td", "th"):
                if "".join(self.inline).strip():
                    self.inline.append(" | ")
                self.walk(child)
            elif child.name in BLOCKS:
                self.end_line()
                self.walk(child)
                self.end_line()
            else:
                self.walk(child)


def read_html(data: bytes) -> list[Section]:
    soup = BeautifulSoup(data, "html.parser")
    root = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.body or soup

    for tag in root.find_all(CLUTTER):
        tag.decompose()
    for tag in root.select("a.headerlink"):  # the "¶" link next to headings
        tag.decompose()
    if root.name not in ("main", "div"):  # a page banner, unless it holds a title
        for tag in root.find_all("header"):
            if not tag.find(list(HEADINGS)):
                tag.decompose()

    collector = _Collector()
    collector.walk(root)
    collector.end_section()
    return collector.sections

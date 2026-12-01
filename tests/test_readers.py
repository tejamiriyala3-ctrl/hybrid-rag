"""Does each reader produce clean text with the right labels?"""

from hybrid_rag.ingestion.readers.html_reader import read_html
from hybrid_rag.ingestion.readers.markdown_reader import read_markdown
from hybrid_rag.ingestion.readers.pdf_reader import read_pdf
from hybrid_rag.ingestion.readers.text_reader import read_text

MARKDOWN = b"""Intro text.

# Setup

Read the [guide](https://example.com/a_(b)) and set `max_connections`.

```python
# this comment is not a heading
client = Client(
    timeout=5.0)  # [not](a-link)
```

---

## `Client` options { #options }

!!! warning "Careful"
    Close the client.

::: httpx.Client
    :docstring:

<p align="center"><em>Fast.</em></p>
"""


def test_markdown_splits_on_headings():
    sections = read_markdown(MARKDOWN)
    assert [s.section_heading for s in sections] == [None, "Setup", "Client options"]
    assert all(s.page_number is None for s in sections)


def test_heading_path_includes_parents_even_without_their_own_text():
    source = b"# Packages\n## Plugins\n### Hishel\n\nCache.\n### RESPX\n\nMock.\n## Other\n\nMore."
    assert [s.heading_path for s in read_markdown(source)] == [
        "Packages > Plugins > Hishel", "Packages > Plugins > RESPX", "Packages > Other",
    ]
    html = b"<h1>Packages</h1><h2>Plugins</h2><h3>Hishel</h3><p>Cache.</p><h2>Other</h2><p>x</p>"
    assert [s.heading_path for s in read_html(html)] == [
        "Packages > Plugins > Hishel", "Packages > Other",
    ]


def test_html_marks_code_blocks_with_fences():
    (section,) = read_html(b"<pre>a = 1\n    b = 2</pre><pre>```</pre>")
    assert section.text == "```\na = 1\n    b = 2\n```\n````\n```\n````"


def test_markdown_keeps_code_exactly():
    setup = read_markdown(MARKDOWN)[1].text
    assert "# this comment is not a heading" in setup
    assert "    timeout=5.0)  # [not](a-link)" in setup


def test_markdown_removes_noise_but_keeps_identifiers():
    _, setup, options = read_markdown(MARKDOWN)
    assert "Read the guide and set `max_connections`." in setup.text
    assert "---" not in setup.text
    assert options.text.startswith("Careful:\n    Close the client.")
    assert "Fast." in options.text
    for noise in (":::", ":docstring:", "!!!", "<p", "<em>"):
        assert noise not in options.text


def test_markdown_keeps_angle_brackets_that_are_not_html():
    (section,) = read_markdown(b"It returns <Response [200 OK]>.")
    assert section.text == "It returns <Response [200 OK]>."


def test_markdown_inline_triple_backticks_do_not_open_a_code_block():
    sections = read_markdown(b"```inline``` code\n\n# Next\n\nBody.")
    assert [s.section_heading for s in sections] == [None, "Next"]


def test_control_characters_are_removed():
    assert read_text(b"\x7f item\x00 one")[0].text == " item one"


def test_text_handles_byte_order_mark_and_windows_encoding():
    assert read_text(b"\xef\xbb\xbfhello\r\nworld  ")[0].text == "hello\nworld"
    assert read_text("caf\u00e9".encode("cp1252"))[0].text == "caf\u00e9"


def test_text_empty_file_has_no_sections():
    assert read_text(b"  \n\n ") == []


HTML = b"""<!DOCTYPE html><html><head><style>p {color: red}</style></head><body>
<nav><a href="/">Home menu</a></nav>
<main>
  <h1>Timeouts<a class="headerlink" href="#t">&para;</a></h1>
  <p>Set <code>timeout</code>() on the
     client.</p>
  <script>track()</script>
  <h2>Example</h2>
  <pre><code>with Client() as c:
    c.get(url)</code></pre>
  <table><tr> <th>Name</th> <th>Default</th> </tr></table>
</main>
<footer>Copyright footer</footer>
</body></html>"""


def test_html_headings_and_text():
    first, second = read_html(HTML)
    assert (first.section_heading, first.text) == ("Timeouts", "Set timeout() on the client.")
    assert second.section_heading == "Example"
    assert "with Client() as c:\n    c.get(url)" in second.text
    assert "Name | Default" in second.text


def test_html_removes_menus_and_scripts():
    everything = " ".join(s.text for s in read_html(HTML))
    for noise in ("Home menu", "track()", "color: red", "Copyright footer"):
        assert noise not in everything


def test_pdf_keeps_page_numbers_and_skips_blank_pages(make_pdf):
    sections = read_pdf(make_pdf("First page", "", "Third page"))
    assert [(s.page_number, s.text) for s in sections] == [(1, "First page"), (3, "Third page")]
    assert all(s.section_heading is None for s in sections)

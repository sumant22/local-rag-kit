"""Example client plugin: load .html and .htm files.

Listed in RAG_PLUGINS as `client_plugins.html_loader`. It uses only the public
`local_rag` API, so upgrading the kit does not break it. Headings become Markdown
headings (so `markdown_headings` chunking splits pages at them), lists and table rows
stay on one line each, and scripts, styles, and navigation are skipped.

Limits: UTF-8 pages only (others raise a clear error); no JavaScript-rendered content.
"""

from html.parser import HTMLParser
from pathlib import Path

from langchain_core.documents import Document

import local_rag

SKIPPED = {"script", "style", "noscript", "template", "nav", "svg"}
HEADINGS = {f"h{level}": level for level in range(1, 7)}
BLOCKS = {
    "p",
    "div",
    "section",
    "article",
    "main",
    "header",
    "footer",
    "li",
    "tr",
    "br",
    "table",
    "ul",
    "ol",
    "blockquote",
}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self.current: list[str] = []
        self.skipping = 0
        self.prefix = ""

    def _flush(self) -> None:
        text = " ".join("".join(self.current).split())
        if text:
            self.blocks.append(self.prefix + text)
        self.current, self.prefix = [], ""

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in SKIPPED:
            self.skipping += 1
        elif tag in HEADINGS:
            self._flush()
            self.prefix = "#" * HEADINGS[tag] + " "
        elif tag in BLOCKS:
            self._flush()
            self.prefix = "- " if tag == "li" else ""
        elif tag in ("td", "th") and self.current:
            self.current.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIPPED:
            self.skipping = max(0, self.skipping - 1)
        elif tag in HEADINGS or tag in BLOCKS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.current.append(data)

    def text(self) -> str:
        self._flush()
        return "\n\n".join(self.blocks)


def html_to_text(data: bytes, source: str) -> str:
    try:
        html = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise local_rag.LocalRagError(f"Could not read '{source}' as UTF-8 HTML: {error}") from error
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


def load_html(path: Path, source: str) -> list[Document]:
    text = html_to_text(path.read_bytes(), source)
    return [Document(page_content=text, metadata={"source": source})] if text else []


local_rag.register_loader((".html", ".htm"), load_html, text_format="markdown")

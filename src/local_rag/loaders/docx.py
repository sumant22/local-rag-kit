"""Word .docx loader, parsed with the standard library (zipfile + ElementTree)."""

import io
import re
import zipfile
from collections.abc import Iterator
from xml.etree import ElementTree

from ..errors import LocalRagError

# WordprocessingML namespace. DOCX is parsed with the standard library because lxml
# (needed by python-docx) is blocked by Application Control on some Windows machines.
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
HEADING_STYLE_NAME = re.compile(r"heading ([1-9])")


def _docx_heading_levels(archive: zipfile.ZipFile) -> dict[str, int]:
    """Map paragraph style IDs to heading levels (1-6).

    Style IDs are localized ("Heading1", "Kop1", ...), so match on the style's
    built-in English name or its outline level instead.
    """
    try:
        root = ElementTree.fromstring(archive.read("word/styles.xml"))
    except KeyError:
        return {}
    levels = {}
    for style in root.iter(f"{W}style"):
        style_id = style.get(f"{W}styleId")
        name_element = style.find(f"{W}name")
        name = (name_element.get(f"{W}val", "") if name_element is not None else "").lower()
        outline = style.find(f"{W}pPr/{W}outlineLvl")
        heading = HEADING_STYLE_NAME.fullmatch(name)
        if not style_id:
            continue
        if name == "title":
            levels[style_id] = 1
        elif heading:
            levels[style_id] = int(heading.group(1))
        elif outline is not None and int(outline.get(f"{W}val", "9")) < 9:  # 9 = body text
            levels[style_id] = int(outline.get(f"{W}val", "9")) + 1
    return {style_id: min(level, 6) for style_id, level in levels.items()}


def _docx_blocks(parent: ElementTree.Element) -> Iterator[ElementTree.Element]:
    """Yield body paragraphs and tables in reading order, unwrapping content controls."""
    for child in parent:
        if child.tag in (f"{W}p", f"{W}tbl"):
            yield child
        elif child.tag == f"{W}sdt":
            content = child.find(f"{W}sdtContent")
            if content is not None:
                yield from _docx_blocks(content)


def _docx_paragraph_text(paragraph: ElementTree.Element) -> str:
    parts = []
    for run in paragraph.iter(f"{W}r"):
        for element in run:
            if element.tag == f"{W}t":
                parts.append(element.text or "")
            elif element.tag == f"{W}tab":
                parts.append("\t")
            elif element.tag in (f"{W}br", f"{W}cr"):
                parts.append("\n")
    return "".join(parts).strip()


def _docx_table_text(table: ElementTree.Element) -> str:
    """One line per row, cells separated by " | ", so a row stays together in a chunk."""
    rows = []
    for row in table.findall(f"{W}tr"):
        cells = [
            " ".join(text for paragraph in cell.iter(f"{W}p") if (text := _docx_paragraph_text(paragraph)))
            for cell in row.findall(f"{W}tc")
        ]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def docx_to_text(data: bytes, source: str) -> str:
    """Extract DOCX body text in reading order.

    Word headings become Markdown headings so heading-based chunking works on DOCX.
    Headers, footers, footnotes, and comments are not included.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            body = ElementTree.fromstring(archive.read("word/document.xml")).find(f"{W}body")
            levels = _docx_heading_levels(archive)
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise LocalRagError(
            f"Could not read DOCX '{source}'. It may be damaged, password-protected, or not a .docx file: {exc}"
        ) from exc
    if body is None:
        return ""
    blocks = []
    for block in _docx_blocks(body):
        if block.tag == f"{W}tbl":
            text = _docx_table_text(block)
        else:
            text = _docx_paragraph_text(block)
            style = block.find(f"{W}pPr/{W}pStyle")
            level = levels.get(style.get(f"{W}val", "")) if style is not None else None
            if text and level:
                text = f"{'#' * level} {' '.join(text.split())}"
        if text:
            blocks.append(text)
    return "\n\n".join(blocks)

"""PDF loader: one Document per page with text; running headers/footers removed.

Section labels come from the PDF's outline (bookmarks): each page gets the section open
at its top (`section`) and where sections start on it (`section_marks`, see
chunkers/sections.py).
"""

import json
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from ..cleaning import strip_headers_footers
from ..errors import LocalRagError
from ..settings import get_settings


def load_pdf(path: Path, source: str | None = None) -> list[Document]:
    source = source or path.name
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise LocalRagError(f"Could not read PDF '{source}'. It may be damaged or not a valid PDF: {exc}") from exc

    if reader.is_encrypted:
        raise LocalRagError(f"Cannot read encrypted PDF '{source}'; password-protected PDFs are not supported.")

    try:
        pages = reader.pages
        page_count = len(pages)
    except Exception as exc:
        raise LocalRagError(f"Could not read pages from PDF '{source}': {exc}") from exc

    texts = []
    for page_number in range(1, page_count + 1):
        try:
            texts.append(pages[page_number - 1].extract_text() or "")
        except Exception as exc:
            raise LocalRagError(f"Could not extract text from page {page_number} of PDF '{source}': {exc}") from exc
    if get_settings().pdf_strip_headers:
        texts = strip_headers_footers(texts)

    texts = [text.strip() for text in texts]
    sections = page_sections(texts, outline_entries(reader))
    documents = []
    for page_number, (text, (opening, marks)) in enumerate(zip(texts, sections, strict=True), start=1):
        if not text:
            continue
        metadata: dict[str, str | int] = {"source": source, "page": page_number}
        if opening:
            metadata["section"] = opening
        if marks:
            metadata["section_marks"] = json.dumps([list(mark) for mark in marks], ensure_ascii=False)
        documents.append(Document(page_content=text, metadata=metadata))

    if not documents:
        raise LocalRagError(
            f"No extractable text found in PDF '{source}'. It may be scanned or image-only; OCR is not supported yet."
        )
    return documents


def outline_entries(reader: PdfReader) -> list[tuple[int, str]]:
    """The PDF's bookmarks as (page number, title), in reading order; [] if it has none.

    A damaged outline only costs the section labels, so it never stops the loading.
    """
    entries: list[tuple[int, str]] = []

    def walk(items: list) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item)
                continue
            try:
                page = reader.get_destination_page_number(item) + 1
            except Exception:
                continue
            title = _clean_title(str(getattr(item, "title", "") or ""))
            if page >= 1 and title:
                entries.append((page, title))

    try:
        walk(reader.outline)
    except Exception:
        return []
    return entries


def _clean_title(title: str) -> str:
    # Bookmark titles often carry a typographic apostrophe that decodes as U+FFFD.
    return " ".join(title.replace("�", "'").split())


def _letters(text: str) -> tuple[str, list[int]]:
    """Lower-case letters and digits of `text`, with each one's offset in `text`."""
    kept = [(char.lower(), offset) for offset, char in enumerate(text) if char.isalnum()]
    return "".join(char for char, _ in kept), [offset for _, offset in kept]


def page_sections(texts: list[str], entries: list[tuple[int, str]]) -> list[tuple[str | None, list[tuple[int, str]]]]:
    """Per page: the section open at its top, and where sections start in its text.

    A title is looked for in its page's text (ignoring case, spaces, and punctuation,
    which PDF extraction often changes), after the previous title found on that page;
    one not found is placed at the top of its page.
    """
    by_page: dict[int, list[str]] = {}
    for page, title in entries:
        by_page.setdefault(page, []).append(title)
    result: list[tuple[str | None, list[tuple[int, str]]]] = []
    opening: str | None = None
    for page_number, text in enumerate(texts, start=1):
        letters, offsets = _letters(text)
        marks: list[tuple[int, str]] = []
        search_from = 0
        for title in by_page.get(page_number, []):
            wanted, _ = _letters(title)
            found = letters.find(wanted, search_from) if wanted else -1
            if found >= 0:
                marks.append((offsets[found], title))
                search_from = found + len(wanted)
            else:
                marks.append((marks[-1][0] if marks else 0, title))
        result.append((opening, marks))
        if marks:
            opening = marks[-1][1]
    return result

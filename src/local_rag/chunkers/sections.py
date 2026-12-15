"""Section labels for chunks: the heading in force where each chunk starts.

Runs after every chunking strategy, so citations name a section whatever the strategy.
A loaded Document tells where its sections start in one of two ways:

- `section_marks` metadata: JSON text `[[offset, "title"], ...]`, offsets into the
  Document's text in increasing order (the PDF loader builds it from the PDF outline);
- for Markdown text (`text_format = "markdown"`), its heading lines.

`section` metadata on the Document is the section in force where its text begins (for a
PDF page, the last section started on an earlier page). `section_marks` is consumed here
and never stored.
"""

import json

from langchain_core.documents import Document

from ..errors import LocalRagError
from .markdown_headings import HEADING_LINE

MARKS_KEY = "section_marks"
SECTION_KEY = "section"


def section_marks(document: Document) -> list[tuple[int, str]]:
    """Where sections start in the Document's text, as (offset, title), in order."""
    raw = document.metadata.get(MARKS_KEY)
    if raw is not None:
        try:
            marks = [(int(offset), str(title)) for offset, title in json.loads(str(raw))]
        except (ValueError, TypeError) as error:
            source = document.metadata.get("source")
            raise LocalRagError(f"'{MARKS_KEY}' of {source} must be JSON [[offset, title], ...]: {error}") from error
        return sorted(marks, key=lambda mark: mark[0])
    if document.metadata.get("text_format") == "markdown":
        return [(match.start(), match.group(2)) for match in HEADING_LINE.finditer(document.page_content)]
    return []


def assign_sections(document: Document, chunks: list[Document]) -> None:
    """Label each chunk of `document` with the section in force at the chunk's start."""
    marks = section_marks(document)
    opening = document.metadata.get(SECTION_KEY)
    for chunk in chunks:
        chunk.metadata.pop(MARKS_KEY, None)
        start = int(chunk.metadata.get("start_index", 0))
        section = opening
        for offset, title in marks:
            if offset > start:
                break
            section = title
        if section:
            chunk.metadata[SECTION_KEY] = section
        else:
            chunk.metadata.pop(SECTION_KEY, None)

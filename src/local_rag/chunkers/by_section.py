"""Section chunking: cut at every section start, whatever the file format.

Sections are the ones citations use (sections.py): Markdown and DOCX headings, the PDF
outline, or a loader's `section_marks`. So a chunk never spans two sections and its
section label names the section that holds its text. A section whose text is only its
heading (a heading directly followed by a sub-heading) is joined to the next one, so no
chunk is a bare heading. Long sections are split by fixed size.
"""

from langchain_core.documents import Document

from .fixed import split_spans
from .sections import section_marks


def split_by_sections(document: Document) -> list[Document]:
    text = document.page_content
    offsets = sorted({offset for offset, _ in section_marks(document) if 0 < offset < len(text)})
    ends = [*offsets[1:], len(text)] if offsets else []
    starts = []
    heading_only = False
    for offset, end in zip(offsets, ends, strict=True):
        if not heading_only:
            starts.append(offset)
        # Nothing after the heading's own line: the next section starts in this chunk.
        heading_only = "\n" not in text[offset:end].strip()
    return split_spans(document, starts)

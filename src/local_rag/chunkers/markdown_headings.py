"""Heading chunking: one chunk per Markdown heading section."""

import re

from langchain_core.documents import Document

from .fixed import split_spans

# A Markdown ATX heading line such as "## Delayed baggage".
HEADING_LINE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)


def split_by_headings(document: Document) -> list[Document]:
    """Make one chunk per heading section; sub-split only sections longer than the chunk size.

    Each chunk keeps its heading line so the heading words are embedded with the
    section text. The section label is added for every strategy afterwards (sections.py).
    """
    return split_spans(document, [match.start() for match in HEADING_LINE.finditer(document.page_content)])

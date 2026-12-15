"""Chunkers: split loaded Documents into chunks. One module per strategy.

A chunker is registered under a strategy name with `register_chunker()`. It receives
one Document and returns its chunks, each keeping the Document's metadata and adding
`start_index` (character offset in the Document's text). `split_documents()` then
labels each chunk with its section (sections.py) and numbers the chunks per source.
Index profiles choose a strategy by name.
"""

from collections.abc import Callable

from langchain_core.documents import Document

from ..errors import LocalRagError
from .by_section import split_by_sections
from .fixed import fixed_size_splitter
from .markdown_headings import split_by_headings
from .sections import assign_sections

__all__ = ["Chunker", "chunking_strategies", "register_chunker", "split_documents"]

Chunker = Callable[[Document], list[Document]]
_CHUNKERS: dict[str, Chunker] = {}


def register_chunker(name: str, chunker: Chunker) -> None:
    """Make `chunker` available as strategy `name`; replaces an earlier one with that name."""
    if not name or not name.replace("_", "").isalnum():
        raise LocalRagError(f"Chunking strategy name '{name}' may contain only letters, digits, and underscores.")
    _CHUNKERS[name] = chunker


def chunking_strategies() -> tuple[str, ...]:
    return tuple(_CHUNKERS)


def split_documents(documents: list[Document], strategy: str = "fixed") -> list[Document]:
    """Split documents with the named strategy and number the chunks per source.

    - "fixed": recursive splitting by `chunk_size` characters with `chunk_overlap` overlap
      (defaults 500 and 80; see settings.py) for all documents.
    - "markdown_headings": documents whose text format is "markdown" (Markdown and DOCX
      files) are split at headings; others (such as PDF pages) use fixed-size splitting.
    - "sections": every document is split at its section starts (headings, PDF outline,
      or a loader's section marks), then by fixed size within long sections.
    """
    chunker = _CHUNKERS.get(strategy)
    if chunker is None:
        raise LocalRagError(
            f"Unknown chunking strategy '{strategy}'. Choose one of: {', '.join(chunking_strategies())}."
        )
    chunks: list[Document] = []
    for document in documents:
        own = chunker(document)
        assign_sections(document, own)
        chunks.extend(own)

    counts: dict[str, int] = {}
    for chunk in chunks:
        source = str(chunk.metadata["source"])
        chunk.metadata["chunk"] = counts.get(source, 0)
        counts[source] = int(chunk.metadata["chunk"]) + 1
    return chunks


def split_fixed(document: Document) -> list[Document]:
    return fixed_size_splitter().split_documents([document])


def split_markdown_headings(document: Document) -> list[Document]:
    if document.metadata.get("text_format") == "markdown":
        return split_by_headings(document)
    return split_fixed(document)


register_chunker("fixed", split_fixed)
register_chunker("markdown_headings", split_markdown_headings)
register_chunker("sections", split_by_sections)

"""Fixed-size chunking: recursive splitting by characters with overlap."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..settings import get_settings


def fixed_size_splitter() -> RecursiveCharacterTextSplitter:
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )


def split_spans(document: Document, starts: list[int]) -> list[Document]:
    """Cut the Document's text at `starts`; fixed-size split only spans longer than the chunk size.

    `start_index` of each chunk is the character offset in the original text.
    """
    text = document.page_content
    bounds = sorted({0, *(start for start in starts if 0 < start < len(text))})
    ends = bounds[1:] + [len(text)]
    splitter = fixed_size_splitter()
    chunks = []
    for start, end in zip(bounds, ends, strict=True):
        span_text = text[start:end].strip()
        if not span_text:
            continue
        start += len(text[start:end]) - len(text[start:end].lstrip())
        span = Document(page_content=span_text, metadata=dict(document.metadata))
        if len(span_text) <= get_settings().chunk_size:
            span.metadata["start_index"] = start
            chunks.append(span)
            continue
        for piece in splitter.split_documents([span]):
            piece.metadata["start_index"] = start + int(piece.metadata["start_index"])
            chunks.append(piece)
    return chunks

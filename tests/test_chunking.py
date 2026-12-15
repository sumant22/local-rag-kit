import json

import pytest
from langchain_core.documents import Document

from local_rag.chunkers import split_documents
from local_rag.errors import LocalRagError

from .conftest import HANDBOOK


def test_fixed_chunks_are_numbered_per_source(configure):
    configure(chunk_size=100, chunk_overlap=10)
    documents = [
        Document(page_content=HANDBOOK, metadata={"source": "a.md"}),
        Document(page_content="Short page.", metadata={"source": "b.pdf", "page": 2}),
    ]
    chunks = split_documents(documents)
    a_chunks = [c for c in chunks if c.metadata["source"] == "a.md"]
    assert [c.metadata["chunk"] for c in a_chunks] == list(range(len(a_chunks)))
    assert len(a_chunks) > 1
    assert all(len(c.page_content) <= 100 for c in chunks)
    b_chunk = next(c for c in chunks if c.metadata["source"] == "b.pdf")
    assert b_chunk.metadata["chunk"] == 0
    assert b_chunk.metadata["page"] == 2


def test_start_index_points_into_the_original_text(configure):
    configure(chunk_size=100, chunk_overlap=10)
    for chunk in split_documents([Document(page_content=HANDBOOK, metadata={"source": "a.md"})]):
        start = chunk.metadata["start_index"]
        assert HANDBOOK[start : start + len(chunk.page_content)] == chunk.page_content


def test_markdown_headings_make_one_chunk_per_section():
    chunks = split_documents(
        [Document(page_content=HANDBOOK, metadata={"source": "a.md", "text_format": "markdown"})],
        strategy="markdown_headings",
    )
    sections = [c.metadata.get("section") for c in chunks]
    assert sections == ["Test Handbook", "Trip delays", "Delayed baggage"]
    baggage = chunks[2]
    assert baggage.page_content.startswith("## Delayed baggage")
    assert HANDBOOK[baggage.metadata["start_index"] :].startswith(baggage.page_content)


def test_markdown_headings_leave_pdf_pages_to_fixed_splitting():
    page = Document(
        page_content="# Not a heading in a PDF\nText.", metadata={"source": "x.pdf", "page": 1, "text_format": "plain"}
    )
    chunks = split_documents([page], strategy="markdown_headings")
    assert "section" not in chunks[0].metadata


def test_unknown_strategy_is_rejected():
    with pytest.raises(LocalRagError, match="Unknown chunking strategy"):
        split_documents([], strategy="semantic")


def test_sections_split_pdf_pages_at_outline_marks(configure):
    configure(chunk_size=500, chunk_overlap=0)
    text = "End of the earlier section, a long line.\nNew Part\nFacts of the new part.\nNext Part\nMore facts."
    marks = json.dumps([[text.index("New Part"), "New Part"], [text.index("Next Part"), "Next Part"]])
    page = Document(text, metadata={"source": "a.pdf", "page": 4, "section": "Old", "section_marks": marks})
    chunks = split_documents([page], strategy="sections")
    assert [(c.page_content.splitlines()[0], c.metadata.get("section")) for c in chunks] == [
        ("End of the earlier section, a long line.", "Old"),
        ("New Part", "New Part"),
        ("Next Part", "Next Part"),
    ]
    for chunk in chunks:
        assert text[chunk.metadata["start_index"] :].startswith(chunk.page_content)


def test_sections_join_a_bare_heading_to_the_next_section(configure):
    configure(chunk_size=500, chunk_overlap=0)
    text = "# Guide\n\nIntro.\n\n## Claims\n### Receipts\n\nSend receipts.\n\n## Delays\n\nWait."
    document = Document(text, metadata={"source": "g.md", "text_format": "markdown"})
    chunks = split_documents([document], strategy="sections")
    assert [c.page_content.splitlines()[0] for c in chunks] == ["# Guide", "## Claims", "## Delays"]
    assert "Send receipts." in chunks[1].page_content


def test_sections_without_marks_split_by_fixed_size(configure):
    configure(chunk_size=60, chunk_overlap=0)
    text = "Plain words without any headings. " * 4
    chunks = split_documents([Document(text, metadata={"source": "p.pdf", "page": 1})], strategy="sections")
    assert len(chunks) > 1 and all(len(c.page_content) <= 60 for c in chunks)

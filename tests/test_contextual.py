"""Contextual indexes embed each chunk with its document title and section, but store the chunk's own text."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag.errors import LocalRagError
from local_rag.indexes import get_index
from local_rag.ingestion import contextual_text, index_documents
from local_rag.providers import list_stored_chunks
from local_rag.retrieval import retrieve_documents

from .conftest import HashEmbeddings


def write_indexes(tmp_path: Path, contextual: str = "true") -> Path:
    path = tmp_path / "indexes.toml"
    path.write_text(
        f'[indexes.ctx]\ncollection = "ctx"\nchunking = "markdown_headings"\ncontextual = {contextual}\n',
        encoding="utf-8",
    )
    return path


def test_contextual_text_puts_title_and_section_first():
    chunk = Document(
        page_content="Claim up to $200.",
        metadata={"source": "tax/p530.pdf", "title": "Tax Information for Homeowners", "section": "Trip delays"},
    )
    assert contextual_text(chunk) == (
        "Document: Tax Information for Homeowners\nSection: Trip delays\n\nClaim up to $200."
    )


def test_contextual_text_falls_back_to_the_file_name_and_skips_a_missing_section():
    chunk = Document(page_content="Text.", metadata={"source": "tax/p530.pdf"})
    assert contextual_text(chunk) == "Document: p530\n\nText."


def test_contextual_index_embeds_the_header_but_stores_the_chunk_text(
    tmp_path: Path, handbook: Path, documents_dir: Path, configure, fake_embeddings: HashEmbeddings
):
    metadata = '[files."handbook.md"]\ntitle = "Cedar Travel Plan"\n'
    (documents_dir / "_metadata.toml").write_text(metadata, encoding="utf-8")
    configure(indexes_file=write_indexes(tmp_path), default_collection_version="ctx")
    report = index_documents("ctx")

    stored = list_stored_chunks(get_index("ctx").collection)
    assert len(stored) == report.total_chunks >= 2
    for chunk in stored:
        assert not chunk.page_content.startswith("Document:")
        # The hash embeddings match only for the identical text: the header was embedded.
        best = retrieve_documents(contextual_text(chunk), k=1)[0]
        assert best.metadata["chunk"] == chunk.metadata["chunk"]
        assert best.page_content == chunk.page_content
    assert any(chunk.metadata.get("section") == "Delayed baggage" for chunk in stored)


def test_turning_contextual_on_forces_a_full_rebuild(tmp_path: Path, handbook: Path, configure, fake_embeddings):
    configure(indexes_file=write_indexes(tmp_path, "false"))
    index_documents("ctx")
    configure(indexes_file=write_indexes(tmp_path, "true"))
    report = index_documents("ctx")
    assert (report.mode, report.reason) == ("full", "chunking or text-cleaning settings changed")
    assert index_documents("ctx").mode == "incremental"


def test_contextual_must_be_true_or_false(tmp_path: Path, configure):
    configure(indexes_file=write_indexes(tmp_path, '"yes"'))
    with pytest.raises(LocalRagError, match="'contextual' must be true or false"):
        get_index("ctx")

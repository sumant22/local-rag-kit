"""Loaders and chunkers can be added by registration, without editing core code."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag import chunkers, loaders
from local_rag.chunkers import chunking_strategies, register_chunker, split_documents
from local_rag.errors import LocalRagError
from local_rag.ingestion import load_documents
from local_rag.loaders import register_loader, supported_suffixes


@pytest.fixture(autouse=True)
def restore_registries(monkeypatch: pytest.MonkeyPatch):
    """Registrations made in a test do not leak into other tests."""
    monkeypatch.setattr(loaders, "_LOADERS", dict(loaders._LOADERS))
    monkeypatch.setattr(chunkers, "_CHUNKERS", dict(chunkers._CHUNKERS))


def load_text(path: Path, source: str) -> list[Document]:
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": source})]


def test_built_in_loaders_and_chunkers_are_registered():
    assert supported_suffixes() == (".docx", ".md", ".pdf")
    assert chunking_strategies() == ("fixed", "markdown_headings", "sections")
    assert {suffix: loader.text_format for suffix, loader in loaders.loaders().items()} == {
        ".md": "markdown",
        ".pdf": "plain",
        ".docx": "markdown",
    }


def test_a_registered_loader_is_used_for_its_files(documents_dir: Path):
    (documents_dir / "notes.txt").write_text("Plain notes about baggage.", encoding="utf-8")
    register_loader((".txt", ".TEXT"), load_text)
    assert ".txt" in supported_suffixes() and ".text" in supported_suffixes()
    documents = load_documents()
    assert [d.metadata["source"] for d in documents] == ["notes.txt"]
    assert documents[0].metadata["text_format"] == "plain"


def test_text_format_decides_heading_chunking_not_the_suffix(documents_dir: Path):
    (documents_dir / "guide.txt").write_text("# Guide\n\nIntro.\n\n## Claims\n\nSend receipts.", encoding="utf-8")
    register_loader(".txt", load_text, text_format="markdown")
    chunks = split_documents(load_documents(), strategy="markdown_headings")
    assert [c.metadata["section"] for c in chunks] == ["Guide", "Claims"]


def test_a_registered_chunker_can_be_chosen_by_name():
    register_chunker(
        "whole",
        lambda document: [
            Document(page_content=document.page_content, metadata={**document.metadata, "start_index": 0})
        ],
    )
    chunks = split_documents([Document(page_content="One. Two.", metadata={"source": "a.md"})], strategy="whole")
    assert [(c.page_content, c.metadata["chunk"]) for c in chunks] == [("One. Two.", 0)]
    assert "whole" in chunking_strategies()


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: register_loader("txt", load_text), "must look like '.html'"),
        (lambda: register_loader(".txt", load_text, text_format="html"), "Unknown text format"),
        (lambda: register_chunker("semantic split", lambda d: [d]), "letters, digits, and underscores"),
    ],
)
def test_invalid_registrations_are_clear_errors(call, message: str):
    with pytest.raises(LocalRagError, match=message):
        call()

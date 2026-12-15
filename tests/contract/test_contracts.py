"""Every registered loader and chunking strategy keeps the contract in local_rag.contracts.

A new built-in loader needs a sample file here; a new chunking strategy is checked
automatically. Client repositories run the same checks on their plugins.
"""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag import chunkers, loaders
from local_rag.chunkers import chunking_strategies, register_chunker
from local_rag.contracts import check_chunker, check_loader
from local_rag.loaders import register_loader, supported_suffixes

from ..conftest import HANDBOOK, SAMPLE_PDF
from ..test_documents import _paragraph, make_docx


@pytest.fixture(autouse=True)
def restore_registries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(loaders, "_LOADERS", dict(loaders._LOADERS))
    monkeypatch.setattr(chunkers, "_CHUNKERS", dict(chunkers._CHUNKERS))


def sample_files(folder: Path) -> dict[str, Path]:
    markdown = folder / "sample.md"
    markdown.write_text(HANDBOOK, encoding="utf-8")
    docx = make_docx(folder / "sample.docx", _paragraph("Policy", "Titel") + _paragraph("Claims within 30 days."))
    return {".md": markdown, ".pdf": SAMPLE_PDF, ".docx": docx}


def test_every_built_in_loader_has_a_sample(tmp_path: Path):
    assert set(sample_files(tmp_path)) == set(supported_suffixes())


@pytest.mark.parametrize("suffix", [".md", ".pdf", ".docx"])
def test_built_in_loaders_keep_the_contract(tmp_path: Path, suffix: str):
    assert check_loader(suffix, sample_files(tmp_path)[suffix]) == []


@pytest.mark.parametrize("name", list(chunking_strategies()))
def test_built_in_chunkers_keep_the_contract(name: str):
    assert check_chunker(name) == []


def test_the_loader_check_catches_broken_loaders(tmp_path: Path):
    def sloppy(path: Path, source: str) -> list[Document]:
        text = path.read_bytes().decode("utf-8")  # raw UnicodeDecodeError on damaged files
        return [Document(page_content=text + "\r\n", metadata={"source": path.name, "tags": ["a"], "chunk": 1})]

    register_loader(".txt", sloppy)
    sample = tmp_path / "sample.txt"
    sample.write_text("Some notes.", encoding="utf-8")
    problems = "\n".join(check_loader(".txt", sample))
    for expected in (
        "normalize line endings",
        "'source' must be",
        "['tags'] must be text",
        "['chunk'] is set by the pipeline",
        "must raise LocalRagError",
    ):
        assert expected in problems


def test_the_chunker_check_catches_broken_chunkers():
    def lossy(document: Document) -> list[Document]:
        # Keeps only the first 100 characters and drops the document's metadata.
        return [
            Document(
                page_content=document.page_content[:100],
                metadata={"source": document.metadata["source"], "start_index": 0},
            )
        ]

    register_chunker("lossy", lossy)
    problems = "\n".join(check_chunker("lossy"))
    assert "lost text" in problems and "lost or changed document metadata" in problems

"""Shared fixtures. Tests never need Ollama or the developer's .env / indexes."""

import hashlib
import os
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from local_rag import ingestion, providers, settings

SAMPLE_PDF = settings.PROJECT_ROOT / "data" / "documents" / "nps_visitor_safety.pdf"

HANDBOOK = """# Test Handbook

## Trip delays

When a covered trip is delayed by at least six hours, travelers may claim up to $200 for meals.

## Delayed baggage

If checked baggage is delayed for at least twelve hours, the plan reimburses essentials up to $300.
"""


class HashEmbeddings(Embeddings):
    """Deterministic offline embeddings from a text hash.

    Pure Python on purpose: LangChain's fake uses numpy.random, whose DLL some Windows
    Application Control policies block.
    """

    size = 16

    def embed_query(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [byte / 255 for byte in digest[: self.size]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Ignore the real .env and RAG_ variables; point data folders at a temp directory."""
    for name in list(os.environ):
        if name.upper().startswith(settings.ENV_PREFIX):
            monkeypatch.delenv(name)
    missing_env = tmp_path / "no.env"
    monkeypatch.setattr(settings, "ENV_FILE", missing_env)
    monkeypatch.setitem(settings.Settings.model_config, "env_file", missing_env)
    monkeypatch.setenv("RAG_DOCUMENTS_DIR", str(tmp_path / "documents"))
    monkeypatch.setenv("RAG_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("RAG_QUERY_LOG_FILE", str(tmp_path / "logs" / "queries.jsonl"))
    settings.get_settings.cache_clear()
    yield
    settings.get_settings.cache_clear()


@pytest.fixture
def configure(monkeypatch: pytest.MonkeyPatch) -> Callable[..., settings.Settings]:
    """Set RAG_ variables for one test and return fresh settings."""

    def apply(**values: object) -> settings.Settings:
        for key, value in values.items():
            monkeypatch.setenv(f"RAG_{key.upper()}", str(value))
        settings.get_settings.cache_clear()
        return settings.get_settings()

    return apply


@pytest.fixture
def documents_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "documents"
    folder.mkdir()
    return folder


@pytest.fixture
def handbook(documents_dir: Path) -> Path:
    path = documents_dir / "handbook.md"
    path.write_text(HANDBOOK, encoding="utf-8")
    return path


@pytest.fixture
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> HashEmbeddings:
    """Replace the embedding provider with a deterministic offline fake."""
    fake = HashEmbeddings()
    monkeypatch.setattr(providers, "get_embeddings", lambda: fake)
    monkeypatch.setattr(ingestion, "get_embeddings", lambda: fake)
    return fake

"""This client's plugins keep the kit's contracts (run: uv run python -m pytest)."""

from pathlib import Path

import local_rag

ROOT = Path(__file__).resolve().parents[1]


def test_html_loader_keeps_the_loader_contract(monkeypatch):
    monkeypatch.setenv("RAG_PLUGINS", "client_plugins.html_loader")
    local_rag.get_settings.cache_clear()
    local_rag.load_plugins()
    assert local_rag.check_loader(".html", ROOT / "documents" / "welcome.html") == []


def test_every_chunking_strategy_keeps_the_contract():
    for name in local_rag.chunking_strategies():
        assert local_rag.check_chunker(name) == []

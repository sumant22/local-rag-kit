"""The client template works end to end: plugin, contracts, config, index, question set.

This is the proof for the customization-safe base: a new file type (HTML) is added by a
client plugin that uses only the public API, with no change to the kit's code.
"""

import sys
from pathlib import Path

import pytest

from local_rag import chunkers, loaders, plugins, settings
from local_rag.contracts import check_chunker, check_loader
from local_rag.evaluation import load_eval_set
from local_rag.ingestion import index_documents
from local_rag.plugins import load_plugins
from local_rag.retrieval import retrieve_documents

TEMPLATE = settings.KIT_ROOT / "examples" / "client_template"


@pytest.fixture
def client_repo(monkeypatch: pytest.MonkeyPatch, configure, tmp_path: Path):
    """Run as if the template were the client's repository (its folder is the project root)."""
    monkeypatch.setattr(loaders, "_LOADERS", dict(loaders._LOADERS))
    monkeypatch.setattr(chunkers, "_CHUNKERS", dict(chunkers._CHUNKERS))
    monkeypatch.setattr(plugins, "_loaded", [])
    # A fresh import per test, as in a real run (Python caches imported modules).
    for name in [n for n in sys.modules if n == "client_plugins" or n.startswith("client_plugins.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(settings, "PROJECT_ROOT", TEMPLATE)
    monkeypatch.syspath_prepend(str(TEMPLATE))
    # The values from the template's .env.example; relative paths resolve against the template.
    return configure(
        documents_dir="documents",
        indexes_file="config/indexes.toml",
        eval_set="evals/questions.toml",
        default_collection_version="main",
        plugins="client_plugins.html_loader",
        chroma_dir=tmp_path / "chroma",
    )


def test_settings_resolve_against_the_client_folder(client_repo):
    assert client_repo.documents_dir == TEMPLATE / "documents"
    assert client_repo.indexes_file == TEMPLATE / "config" / "indexes.toml"


def test_the_html_plugin_keeps_the_contracts(client_repo):
    assert load_plugins() == ["client_plugins.html_loader"]
    assert check_loader(".html", TEMPLATE / "documents" / "welcome.html") == []
    assert check_loader(".htm", TEMPLATE / "documents" / "welcome.html") != []  # the sample must match the suffix
    assert all(check_chunker(name) == [] for name in ("fixed", "markdown_headings"))


def test_the_template_indexes_and_answers_retrieval(client_repo, fake_embeddings):
    report = index_documents("main")  # loads the plugin itself
    assert report.added == ["welcome.html"] and not report.failed
    chunks = retrieve_documents("refund", k=report.total_chunks)
    sections = {c.metadata.get("section") for c in chunks}
    assert {"Northwind Support Guide", "Opening hours", "Refunds", "Shipping fees"} <= sections
    text = "\n".join(c.page_content for c in chunks)
    assert "International | EUR 14.90" in text and "- Keep the original receipt." in text
    assert "console.log" not in text and "Home" not in text  # script and navigation skipped


def test_the_template_question_set_is_valid(client_repo):
    eval_set = load_eval_set()
    assert [q.id for q in eval_set.questions] == ["N1", "N2", "N3"]

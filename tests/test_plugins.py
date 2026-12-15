"""Client plugins named in RAG_PLUGINS extend the kit through the public API."""

import itertools
from pathlib import Path

import pytest

from local_rag import chunkers, cli, loaders, plugins
from local_rag.errors import LocalRagError
from local_rag.ingestion import load_documents
from local_rag.plugins import load_plugins, plugin_names

_counter = itertools.count()


@pytest.fixture(autouse=True)
def isolated_plugins(monkeypatch: pytest.MonkeyPatch):
    """Each test starts with no plugins loaded and leaves the registries as they were."""
    monkeypatch.setattr(plugins, "_loaded", [])
    monkeypatch.setattr(loaders, "_LOADERS", dict(loaders._LOADERS))
    monkeypatch.setattr(chunkers, "_CHUNKERS", dict(chunkers._CHUNKERS))


@pytest.fixture
def plugin_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A fresh importable package per test (module names never repeat, so imports are real)."""
    name = f"client_plugins_{next(_counter)}"
    package = tmp_path / "client" / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(package.parent))
    return name, package


TXT_LOADER = """
from langchain_core.documents import Document

import local_rag

LOADS = []


def load_text(path, source):
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": source})]


LOADS.append(1)
local_rag.register_loader(".txt", load_text)
"""


def test_a_plugin_registers_a_loader_used_by_loading(plugin_package, configure, documents_dir: Path):
    name, package = plugin_package
    (package / "txt_loader.py").write_text(TXT_LOADER, encoding="utf-8")
    (documents_dir / "notes.txt").write_text("Plain notes.", encoding="utf-8")
    configure(plugins=f" {name}.txt_loader , ")
    documents = load_documents()  # loads the plugins itself
    assert [d.metadata["source"] for d in documents] == ["notes.txt"]
    assert plugins.loaded_plugins() == [f"{name}.txt_loader"]


def test_each_plugin_is_imported_once(plugin_package, configure):
    import importlib

    name, package = plugin_package
    (package / "txt_loader.py").write_text(TXT_LOADER, encoding="utf-8")
    configure(plugins=f"{name}.txt_loader,{name}.txt_loader")
    assert plugin_names() == [f"{name}.txt_loader"]
    load_plugins()
    load_plugins()
    assert importlib.import_module(f"{name}.txt_loader").LOADS == [1]


@pytest.mark.parametrize(
    ("module_body", "plugin", "message"),
    [
        (None, "missing_client_module", "could not be imported"),
        ("raise RuntimeError('boom')", "{name}.broken", "failed while loading: RuntimeError\\('boom'\\)"),
        (
            "import local_rag\nlocal_rag.register_loader('txt', None)",
            "{name}.broken",
            "Plugin '.*broken': Loader suffix",
        ),
        (None, "client-plugins.loader", "not a Python module name"),
    ],
)
def test_plugin_problems_are_clear_errors(plugin_package, configure, module_body, plugin: str, message: str):
    name, package = plugin_package
    if module_body is not None:
        (package / "broken.py").write_text(module_body, encoding="utf-8")
    configure(plugins=plugin.format(name=name))
    with pytest.raises(LocalRagError, match=message):
        load_plugins()


def test_config_show_lists_loaded_plugins(plugin_package, configure, capsys: pytest.CaptureFixture[str]):
    name, package = plugin_package
    (package / "txt_loader.py").write_text(TXT_LOADER, encoding="utf-8")
    settings = configure(plugins=f"{name}.txt_loader")
    cli.show_config(settings)
    output = capsys.readouterr().out
    assert f"Plugins (RAG_PLUGINS): {name}.txt_loader" in output
    assert f".txt     plain     {name}.txt_loader.load_text" in output

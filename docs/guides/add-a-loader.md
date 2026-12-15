# Add a loader (a new file type)

A loader turns one file into LangChain `Document`s. It is registered for one or more suffixes and labels its text as `markdown` (headings marked with `#`, so `markdown_headings` can split at them) or `plain`.

## In a client repository (usual)

1. Write `client_plugins/<name>.py` that imports only `local_rag` and registers the loader. The worked example is [html_loader.py](../../examples/client_template/client_plugins/html_loader.py):

   ```python
   from pathlib import Path

   from langchain_core.documents import Document

   import local_rag


   def load_xyz(path: Path, source: str) -> list[Document]:
       text = ...  # read the file; raise local_rag.LocalRagError with a clear message if it is damaged
       return [Document(page_content=text, metadata={"source": source})] if text else []


   local_rag.register_loader(".xyz", load_xyz, text_format="plain")
   ```

2. Add the module to `RAG_PLUGINS` in `.env` (comma-separated), for example `RAG_PLUGINS=client_plugins.xyz_loader`.
3. Add a small, non-confidential sample file and a contract test in `tests/`:

   ```python
   def test_xyz_loader_keeps_the_contract(monkeypatch):
       monkeypatch.setenv("RAG_PLUGINS", "client_plugins.xyz_loader")
       local_rag.get_settings.cache_clear()
       local_rag.load_plugins()
       assert local_rag.check_loader(".xyz", SAMPLES / "sample.xyz") == []
   ```

4. `uv run python -m pytest`, then `config show` (the loader is listed), `index`, and [the evaluation gate](evaluation-gate.md).

## In the kit (a file type every client needs)

One module in `src/local_rag/loaders/`, registered at the bottom of `loaders/__init__.py`; a generated sample in `tests/contract/test_contracts.py` (`sample_files`) and the suffix in its parameter list; the README list of supported files; a CHANGELOG entry.

## What the contract checks (`check_loader`)

Documents with text and the given `source`; flat metadata values; pipeline keys (`chunk`, `start_index`, `content_hash`, ...) left alone; the same file gives the same result; a damaged file raises `LocalRagError` (so indexing reports that file and continues) or returns nothing, never another exception. Formats with pages add `page` metadata, as the PDF loader does.

**Sections for citations.** Markdown text (`text_format = "markdown"`) gets its sections from heading lines with no work in the loader. Other formats can say where sections start with `section_marks` metadata: JSON text `[[offset, "title"], ...]`, offsets into the Document's text. A Document may also carry `section`, the section in force where its text begins (the PDF loader sets it on pages that continue a section). After chunking, every chunk gets the section in force at its start; `section_marks` is consumed and never stored. The contract checks that `section_marks` is valid JSON of that shape.

Plugins run with the kit's rights: use only code you trust.

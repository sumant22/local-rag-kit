"""File loaders: turn one file into LangChain Documents. One module per file type.

A loader is registered for one or more file suffixes with `register_loader()`. It
receives the file path and its source ID (the path relative to the documents folder)
and returns Documents with at least `source` in their metadata; it raises
`LocalRagError` for a file it cannot read. Each loader also declares the format of the
text it returns ("markdown" or "plain"), which chunkers use instead of file suffixes.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from ..errors import LocalRagError
from .docx import docx_to_text
from .markdown import markdown_to_text
from .pdf import load_pdf

__all__ = [
    "TEXT_FORMATS",
    "Loader",
    "docx_to_text",
    "load_file",
    "load_pdf",
    "loaders",
    "markdown_to_text",
    "register_loader",
    "supported_suffixes",
]

# "markdown": text may contain Markdown headings (heading chunking can use them).
TEXT_FORMATS = ("markdown", "plain")
LoadFunction = Callable[[Path, str], list[Document]]


@dataclass(frozen=True)
class Loader:
    load: LoadFunction
    text_format: str
    name: str


_LOADERS: dict[str, Loader] = {}


def register_loader(suffixes: str | tuple[str, ...], load: LoadFunction, text_format: str = "plain") -> None:
    """Make `load` the loader for files with these suffixes (".html", ...); replaces an earlier one."""
    if text_format not in TEXT_FORMATS:
        raise LocalRagError(f"Unknown text format '{text_format}'. Choose one of: {', '.join(TEXT_FORMATS)}.")
    for suffix in (suffixes,) if isinstance(suffixes, str) else suffixes:
        if not suffix.startswith(".") or len(suffix) < 2:
            raise LocalRagError(f"Loader suffix '{suffix}' must look like '.html'.")
        name = f"{load.__module__}.{load.__qualname__}"
        _LOADERS[suffix.lower()] = Loader(load=load, text_format=text_format, name=name)


def loaders() -> dict[str, Loader]:
    """Registered loaders by suffix (a copy)."""
    return dict(_LOADERS)


def supported_suffixes() -> tuple[str, ...]:
    return tuple(sorted(_LOADERS))


def load_file(path: Path, source: str) -> list[Document]:
    """Read one file with the loader registered for its suffix; label each Document's text format."""
    loader = _LOADERS.get(path.suffix.lower())
    if loader is None:
        raise LocalRagError(f"No loader for '{source}'. Supported: {', '.join(supported_suffixes())}.")
    documents = loader.load(path, source)
    for document in documents:
        document.metadata["text_format"] = loader.text_format
    return documents


def _single_document(text: str, source: str) -> list[Document]:
    text = text.strip()
    return [Document(page_content=text, metadata={"source": source})] if text else []


def load_markdown(path: Path, source: str) -> list[Document]:
    try:
        text = markdown_to_text(path.read_bytes())
    except UnicodeDecodeError as error:
        raise LocalRagError(f"Could not read '{source}' as UTF-8 text: {error}") from error
    return _single_document(text, source)


def load_docx(path: Path, source: str) -> list[Document]:
    return _single_document(docx_to_text(path.read_bytes(), source), source)


register_loader(".md", load_markdown, text_format="markdown")
register_loader(".pdf", load_pdf, text_format="plain")
# Word headings are converted to Markdown headings on loading.
register_loader(".docx", load_docx, text_format="markdown")

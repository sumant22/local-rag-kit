"""Ingestion pipeline: discover files -> load -> chunk -> embed -> store.

Loading reads every supported file (see `loaders`), merges optional per-file metadata,
and hashes each document; indexing compares hashes with the index and only chunks and
embeds what changed.
"""

import hashlib
import json
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from .chunkers import chunking_strategies, split_documents
from .errors import LocalRagError
from .indexes import (
    CHUNKING_KEY,
    EMBEDDING_DIMENSIONS_KEY,
    EMBEDDING_MODEL_KEY,
    EMBEDDING_PROVIDER_KEY,
    INDEX_FORMAT,
    INDEX_FORMAT_KEY,
    IndexProfile,
    get_index,
)
from .loaders import load_file, supported_suffixes
from .plugins import load_plugins
from .providers import add_embedded_chunks, get_collection_metadata, get_embeddings, list_indexed_chunks
from .providers import get_vector_store as open_store
from .settings import get_settings

MetadataValue = str | int | float | bool
# Hex characters kept from SHA-256: 64 bits, ample to tell document versions apart.
HASH_LENGTH = 16
# Keys the pipeline sets itself; the metadata file may not override them.
RESERVED_METADATA_KEYS = {
    "source",
    "page",
    "chunk",
    "start_index",
    "section",
    "section_marks",
    "content_hash",
    "doc_hash",
    "text_format",
}


def load_extra_metadata(documents_dir: Path) -> dict[str, dict[str, MetadataValue]]:
    """Read optional per-file metadata (department, category, ...) from the metadata file.

    Format (TOML), keyed by the file's path relative to the documents folder:

        [files."travel_handbook.md"]
        department = "claims"
    """
    path = documents_dir / get_settings().metadata_file
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as error:
        raise LocalRagError(f"Could not parse metadata file {path}: {error}") from error
    files = data.get("files", {})
    if not isinstance(files, dict):
        raise LocalRagError(f"Metadata file {path}: [files] must be a table keyed by file name.")
    result: dict[str, dict[str, MetadataValue]] = {}
    for source, values in files.items():
        if not isinstance(values, dict):
            raise LocalRagError(f'Metadata file {path}: [files."{source}"] must be a table of key = value.')
        reserved = sorted(set(values) & RESERVED_METADATA_KEYS)
        if reserved:
            raise LocalRagError(f"Metadata file {path}: '{source}' sets reserved key(s) {', '.join(reserved)}.")
        for key, value in values.items():
            # Vector stores accept only flat scalar metadata.
            if not isinstance(value, str | int | float | bool):
                raise LocalRagError(f"Metadata file {path}: '{source}'.{key} must be text, a number, or true/false.")
        result[source] = dict(values)
    return result


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:HASH_LENGTH]


def discover_files(documents_dir: Path, include_subfolders: bool = True) -> list[Path]:
    """Supported files under the folder, sorted by relative path.

    Skips hidden files and folders (".git", ...) and Word lock files ("~$report.docx").
    """
    suffixes = supported_suffixes()
    found = []
    for folder, subfolders, files in documents_dir.walk():
        subfolders[:] = sorted(name for name in subfolders if not name.startswith(".")) if include_subfolders else []
        found.extend(
            folder / name
            for name in files
            if Path(name).suffix.lower() in suffixes and not name.startswith((".", "~$"))
        )
    return sorted(found, key=lambda path: path.relative_to(documents_dir).as_posix().lower())


def load_documents(
    failed: list[tuple[str, str]] | None = None,
    documents_dir: Path | None = None,
    sources: tuple[str, ...] | None = None,
) -> list[Document]:
    """Load every supported file: one Document per Markdown or DOCX file or PDF page.

    Reads `documents_dir`, or RAG_DOCUMENTS_DIR when None. Subfolders are included
    unless the `include_subfolders` setting is off. `sources` (paths relative to the
    folder) limits loading to those files; the others are never read, so a small index
    over a large folder stays fast.

    A file that cannot be read raises `LocalRagError`, unless `failed` is given and the
    `on_file_error` setting is "skip": then `(source, reason)` is appended to `failed`
    and the remaining files are still loaded.

    Each Document carries `source` (its stable document ID: the path relative to the
    documents folder), `content_hash` (of the file bytes, for duplicate detection),
    `doc_hash` (of the bytes plus extra metadata, for change detection), and any extra
    metadata from the metadata file.
    """
    load_plugins()  # client loaders must be registered before files are discovered
    settings = get_settings()
    documents_dir = settings.documents_dir if documents_dir is None else documents_dir
    if not documents_dir.is_dir():
        raise LocalRagError(
            f"Documents folder not found: {documents_dir}. Check RAG_DOCUMENTS_DIR or the index's documents_dir."
        )
    paths = discover_files(documents_dir, settings.include_subfolders)
    if not paths:
        raise LocalRagError(f"No supported documents ({', '.join(supported_suffixes())}) found under {documents_dir}.")
    extra_metadata = load_extra_metadata(documents_dir)
    unknown = sorted(set(extra_metadata) - {path.relative_to(documents_dir).as_posix() for path in paths})
    if unknown:
        raise LocalRagError(f"Metadata file lists file(s) not in the documents folder: {', '.join(unknown)}.")
    if sources is not None:
        paths = [path for path in paths if path.relative_to(documents_dir).as_posix() in sources]
        if not paths:
            raise LocalRagError(
                f"None of the sources ({', '.join(sources)}) is in {documents_dir}; check the index's sources."
            )

    documents = []
    for path in paths:
        source = path.relative_to(documents_dir).as_posix()
        try:
            data = path.read_bytes()
            pages = load_file(path, source)
        except (LocalRagError, OSError, UnicodeDecodeError) as error:
            reason = str(error) if isinstance(error, LocalRagError) else f"Could not read '{source}': {error}"
            if failed is None or settings.on_file_error == "stop":
                raise LocalRagError(reason) from error
            failed.append((source, reason))
            continue
        extra = extra_metadata.get(source, {})
        common = {
            "content_hash": _hash(data),
            # Extra metadata is part of the hash so editing it re-indexes the document.
            "doc_hash": _hash(data + json.dumps(extra, sort_keys=True).encode("utf-8")),
            **extra,
        }
        for page in pages:
            page.metadata.update(common)
        documents.extend(pages)

    if not documents:
        if failed:
            raise LocalRagError(
                f"No documents could be loaded from {documents_dir}; {len(failed)} file(s) failed: "
                + "; ".join(reason for _, reason in failed)
            )
        raise LocalRagError(f"No non-empty text documents found under {documents_dir}.")
    return documents


def _documents_for(profile: IndexProfile, failed: list[tuple[str, str]] | None = None) -> list[Document]:
    return load_documents(failed, documents_dir=profile.documents_dir, sources=profile.sources)


@dataclass
class IndexReport:
    """What an `index` run did, by document (source path)."""

    version: str
    mode: str  # "full" or "incremental"
    reason: str = ""
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    duplicates: list[tuple[str, str]] = field(default_factory=list)  # (skipped file, same content as)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (file, reason); earlier chunks kept
    chunks_added: int = 0
    chunks_deleted: int = 0
    total_chunks: int = 0


def chunk_id(chunk: Document) -> str:
    """Stable ID: document path + content hash + position, so one file's edits never shift another's IDs."""
    return f"{chunk.metadata['source']}::{chunk.metadata['doc_hash']}::{chunk.metadata['chunk']}"


def contextual_text(chunk: Document) -> str:
    """The text embedded for a chunk of a contextual index: document title and section, then the chunk.

    A chunk alone often lacks the words a question uses ("Publication 530", "first-time
    homebuyer"); its document and section supply them. Only the embedding sees this
    header: the stored text, keyword search, reranking, and the answer prompt do not.
    """
    title = str(chunk.metadata.get("title") or Path(str(chunk.metadata["source"])).stem)
    header = f"Document: {title}\n"
    section = chunk.metadata.get("section")
    if section:
        header += f"Section: {section}\n"
    return f"{header}\n{chunk.page_content}"


def _chunking_signature(profile: IndexProfile) -> str:
    """Settings that change chunk text or what is embedded; stored chunks are reused only while this matches."""
    settings = get_settings()
    signature = f"{profile.chunking}:{settings.chunk_size}:{settings.chunk_overlap}"
    # Suffixes appended only when on, so indexes built before an option existed still match.
    if settings.pdf_strip_headers:
        signature += ":pdf-strip-headers"
    return signature + (":contextual" if profile.contextual else "")


def _collection_metadata(profile: IndexProfile) -> dict[str, str | int]:
    settings = get_settings()
    return {
        EMBEDDING_PROVIDER_KEY: settings.embedding_provider,
        EMBEDDING_MODEL_KEY: settings.embedding_model,
        EMBEDDING_DIMENSIONS_KEY: len(get_embeddings().embed_query("dimension check")),
        CHUNKING_KEY: _chunking_signature(profile),
        INDEX_FORMAT_KEY: INDEX_FORMAT,
    }


def _full_rebuild_reason(profile: IndexProfile) -> str:
    """Why the stored index cannot be updated in place ("" if it can)."""
    settings = get_settings()
    stored = get_collection_metadata(profile.collection)
    if stored is None:
        return "no existing index"
    if stored.get(INDEX_FORMAT_KEY) != INDEX_FORMAT:
        return "index was built by an older version of the indexing code"
    if (stored.get(EMBEDDING_PROVIDER_KEY), stored.get(EMBEDDING_MODEL_KEY)) != (
        settings.embedding_provider,
        settings.embedding_model,
    ):
        return "embedding model changed"
    if stored.get(CHUNKING_KEY) != _chunking_signature(profile):
        return "chunking or text-cleaning settings changed"
    return ""


def _group_by_source(documents: list[Document], report: IndexReport) -> dict[str, list[Document]]:
    """Group pages by document; skip files whose content duplicates an earlier file."""
    by_source: dict[str, list[Document]] = {}
    first_with_content: dict[str, str] = {}
    for document in documents:
        source = str(document.metadata["source"])
        if source in by_source:
            by_source[source].append(document)
            continue
        original = first_with_content.setdefault(str(document.metadata["content_hash"]), source)
        if original != source:
            if (source, original) not in report.duplicates:
                report.duplicates.append((source, original))
            continue
        by_source[source] = [document]
    return by_source


ProgressCallback = Callable[[int, int], None]


def _add_in_batches(
    store: VectorStore,
    chunks: list[Document],
    progress: ProgressCallback | None,
    contextual_collection: str | None = None,
) -> None:
    """Embed and store chunks in batches, calling `progress(done, total)` after each batch.

    With `contextual_collection` set, each chunk is embedded from `contextual_text()` and
    stored in that collection with its own text.

    If a batch fails (Ollama stopped, Ctrl+C, ...), chunks of documents that were only
    partly stored are removed again, so every document in the index is complete and the
    next `index` run re-embeds only what is missing.
    """
    batch_size = get_settings().embed_batch_size
    remaining = Counter(str(chunk.metadata["source"]) for chunk in chunks)
    stored: dict[str, list[str]] = {}
    done = 0
    try:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            ids = [chunk_id(chunk) for chunk in batch]
            if contextual_collection is None:
                store.add_documents(batch, ids=ids)
            else:
                vectors = get_embeddings().embed_documents([contextual_text(chunk) for chunk in batch])
                add_embedded_chunks(contextual_collection, batch, ids, vectors)
            for chunk, stored_id in zip(batch, ids, strict=True):
                source = str(chunk.metadata["source"])
                remaining[source] -= 1
                stored.setdefault(source, []).append(stored_id)
            done += len(batch)
            if progress:
                progress(done, len(chunks))
    except BaseException:
        partial = [stored_id for source, ids in stored.items() if remaining[source] > 0 for stored_id in ids]
        if partial:
            store.delete(ids=partial)
        raise


def index_documents(version: str, full: bool = False, progress: ProgressCallback | None = None) -> IndexReport:
    """Bring a collection up to date with the documents folder.

    Incremental by default: only new or changed documents are chunked and embedded,
    removed documents are deleted, unchanged ones are skipped. A full rebuild happens
    when asked for, or when the stored index cannot be reused (no index yet, older
    format, different embedding model, or different chunking settings).

    Files that cannot be read are listed in `report.failed` (unless `on_file_error` is
    "stop"); their chunks from earlier runs are kept rather than deleted.
    """
    load_plugins()  # a client chunker may be named by the profile
    profile = get_index(version)
    if profile.chunking not in chunking_strategies():
        raise LocalRagError(
            f"Index '{version}' uses unknown chunking strategy '{profile.chunking}' (indexes file). "
            f"Choose one of: {', '.join(chunking_strategies())}."
        )
    settings = get_settings()
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    collection = profile.collection
    reason = "requested with --full" if full else _full_rebuild_reason(profile)
    report = IndexReport(version=version, mode="full" if reason else "incremental", reason=reason)
    current = _group_by_source(_documents_for(profile, report.failed), report)
    failed_sources = {source for source, _ in report.failed}

    if reason:
        store = open_store(collection, metadata=_collection_metadata(profile), reset=True)
        indexed: dict[str, tuple[set[str], list[str]]] = {}
    else:
        store = open_store(collection)
        indexed = {}
        for stored_id, meta in list_indexed_chunks(collection).items():
            hashes, ids = indexed.setdefault(str(meta.get("source")), (set(), []))
            hashes.add(str(meta.get("doc_hash")))
            ids.append(stored_id)

    to_embed: list[Document] = []
    stale_ids: list[str] = []
    for source, pages in current.items():
        if source not in indexed:
            report.added.append(source)
            to_embed.extend(pages)
        elif indexed[source][0] == {str(pages[0].metadata["doc_hash"])}:
            report.unchanged.append(source)
        else:
            report.updated.append(source)
            to_embed.extend(pages)
            stale_ids.extend(indexed[source][1])
    for source, (_, ids) in indexed.items():
        if source not in current and source not in failed_sources:
            report.deleted.append(source)
            stale_ids.extend(ids)

    if stale_ids:
        store.delete(ids=stale_ids)
    if to_embed:
        chunks = split_documents(to_embed, strategy=profile.chunking)
        _add_in_batches(store, chunks, progress, collection if profile.contextual else None)
        report.chunks_added = len(chunks)
    report.chunks_deleted = len(stale_ids)
    report.total_chunks = len(list_indexed_chunks(collection))
    return report

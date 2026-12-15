"""Index profiles: which collection, documents, chunking, and prompt each index uses.

Profiles live in a TOML file (setting `RAG_INDEXES_FILE`, default `config/indexes.toml`),
one table per index:

    [indexes.v2]
    collection = "cedar_handbook_v2"
    chunking = "fixed"

So a client adds or changes an index in configuration, not code. Also defines the keys
recorded on each collection, shared by indexing (writes them) and retrieval (checks them).
"""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .errors import LocalRagError
from .settings import get_settings, resolve_path

# Keys recorded on each collection when it is (re)built, so a query with a different
# embedding model is refused instead of silently returning meaningless matches.
EMBEDDING_PROVIDER_KEY = "embedding_provider"
EMBEDDING_MODEL_KEY = "embedding_model"
EMBEDDING_DIMENSIONS_KEY = "embedding_dimensions"
# Chunking settings and ID format the stored chunks were built with: if either differs,
# stored chunks cannot be reused and the next index run rebuilds the collection.
CHUNKING_KEY = "chunking"
INDEX_FORMAT_KEY = "index_format"
# 2 = stable IDs "<source>::<doc_hash>::<chunk>" with doc_hash metadata;
# 3 = Markdown line endings normalized (stored chunk text of CRLF files changed);
# 4 = every chunk labelled with its section (PDF outline, Markdown/DOCX headings) for citations.
INDEX_FORMAT = 4

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_PROFILE_KEYS = {
    "collection",
    "chunking",
    "contextual",
    "sources",
    "documents_dir",
    "prompt",
    "retrieval",
    "description",
}


@dataclass(frozen=True)
class IndexProfile:
    name: str
    collection: str
    chunking: str = "fixed"
    # Embed each chunk with its document title and section in front (stored text unchanged).
    contextual: bool = False
    # Only these files (paths relative to the documents folder); None = every file.
    sources: tuple[str, ...] | None = None
    # Documents folder of this index; None = RAG_DOCUMENTS_DIR.
    documents_dir: Path | None = None
    prompt: str = "default"
    # Retrieval method for this index; None = RAG_RETRIEVAL_METHOD.
    retrieval: str | None = None
    description: str = ""


def _text(value: object, where: str, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LocalRagError(f"{where}: '{key}' must be non-empty text.")
    return value.strip()


def _profile(name: str, raw: object, path: Path) -> IndexProfile:
    where = f"{path.name} [indexes.{name}]"
    if not NAME.fullmatch(name):
        raise LocalRagError(f"{where}: index names may contain letters, digits, '_' and '-'.")
    if not isinstance(raw, dict):
        raise LocalRagError(f"{where} must be a table of key = value.")
    unknown = sorted(set(raw) - _PROFILE_KEYS)
    if unknown:
        raise LocalRagError(
            f"{where}: unknown key(s) {', '.join(unknown)}. Allowed: {', '.join(sorted(_PROFILE_KEYS))}."
        )
    sources = raw.get("sources")
    if sources is not None:
        if not isinstance(sources, list) or not sources:
            raise LocalRagError(f"{where}: 'sources' must be a non-empty list of file paths.")
        sources = tuple(_text(source, where, "sources") for source in sources)
    documents_dir = raw.get("documents_dir")
    if documents_dir is not None:
        documents_dir = Path(_text(documents_dir, where, "documents_dir"))
        documents_dir = resolve_path(documents_dir)
    contextual = raw.get("contextual", False)
    if not isinstance(contextual, bool):
        raise LocalRagError(f"{where}: 'contextual' must be true or false.")
    prompt = _text(raw.get("prompt", "default"), where, "prompt")
    if not NAME.fullmatch(prompt):
        raise LocalRagError(f"{where}: 'prompt' must be a prompt folder name such as \"default\".")
    return IndexProfile(
        name=name,
        collection=_text(raw.get("collection"), where, "collection"),
        chunking=_text(raw.get("chunking", "fixed"), where, "chunking"),
        contextual=contextual,
        sources=sources,
        documents_dir=documents_dir,
        prompt=prompt,
        # Checked against the registered methods at query time: plugins may add methods.
        retrieval=_text(raw["retrieval"], where, "retrieval") if "retrieval" in raw else None,
        description=str(raw.get("description", "")).strip(),
    )


def load_index_profiles(path: Path | None = None) -> dict[str, IndexProfile]:
    """Read and validate every index profile from the indexes file."""
    path = get_settings().indexes_file if path is None else path
    if not path.is_file():
        raise LocalRagError(f"Index profiles file not found: {path}. Check RAG_INDEXES_FILE.")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as error:
        raise LocalRagError(f"Could not parse index profiles file {path}: {error}") from error
    raw_indexes = data.get("indexes")
    if not isinstance(raw_indexes, dict) or not raw_indexes:
        raise LocalRagError(f"{path} defines no indexes; add at least one [indexes.<name>] table.")
    profiles = {name: _profile(name, raw, path) for name, raw in raw_indexes.items()}
    collections = [profile.collection for profile in profiles.values()]
    shared = sorted({c for c in collections if collections.count(c) > 1})
    if shared:
        raise LocalRagError(f"{path}: several indexes use the same collection ({', '.join(shared)}).")
    return profiles


def index_names() -> tuple[str, ...]:
    return tuple(load_index_profiles())


def get_index(name: str | None = None) -> IndexProfile:
    """The named profile, or the default one (RAG_DEFAULT_COLLECTION_VERSION) when name is None."""
    name = get_settings().default_collection_version if name is None else name
    profiles = load_index_profiles()
    if name not in profiles:
        raise LocalRagError(f"Unknown index version '{name}'. Choose one of: {', '.join(profiles)}.")
    return profiles[name]


def reindex_hint(version: str) -> str:
    return f"uv run python -m local_rag index --version {version}"

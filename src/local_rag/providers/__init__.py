"""Provider factories: the only module that knows which concrete model or vector store is used.

Every other module asks for a chat model, embeddings, or a vector store through these
functions and works with LangChain's shared interfaces (`BaseChatModel`, `Embeddings`,
`VectorStore`). Adding a provider means one module in this package (by vendor), its
builder functions in the registries below, and one value in the matching `Literal` in
`settings.py`; callers do not change.
"""

from collections.abc import Callable, Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from ..errors import LocalRagError
from ..settings import Settings, get_settings
from . import chroma, fastembed, ollama

# A reranker scores each text against the question (higher = more relevant).
Reranker = Callable[[str, Sequence[str]], list[float]]

CHAT_PROVIDERS: dict[str, Callable[[Settings], BaseChatModel]] = {
    "ollama": ollama.chat_model,
}

EMBEDDING_PROVIDERS: dict[str, Callable[[Settings], Embeddings]] = {
    "ollama": ollama.embeddings,
}

RERANKER_PROVIDERS: dict[str, Callable[[Settings], Reranker]] = {
    "fastembed": fastembed.reranker,
}

VECTOR_STORE_PROVIDERS: dict[str, Callable[..., VectorStore]] = {
    "chroma": chroma.vector_store,
}

VECTOR_STORE_METADATA_READERS: dict[str, Callable[[Settings, str], dict | None]] = {
    "chroma": chroma.collection_metadata,
}

VECTOR_STORE_CHUNK_READERS: dict[str, Callable[[Settings, str], dict[str, dict]]] = {
    "chroma": chroma.indexed_chunks,
}

VECTOR_STORE_ID_READERS: dict[str, Callable[[Settings, str], list[str]]] = {
    "chroma": chroma.stored_chunk_ids,
}

VECTOR_STORE_DOCUMENT_READERS: dict[str, Callable[[Settings, str], list[Document]]] = {
    "chroma": chroma.stored_chunks,
}

VECTOR_STORE_EMBEDDED_WRITERS: dict[str, Callable[..., None]] = {
    "chroma": chroma.add_embedded_chunks,
}

VECTOR_STORE_FILTER_BUILDERS: dict[str, Callable[[dict], object]] = {
    "chroma": chroma.build_filter,
}


def _pick(registry: dict, name: str, kind: str) -> Callable:
    if name not in registry:
        raise LocalRagError(f"Unknown {kind} provider '{name}'. Available: {', '.join(registry)}.")
    return registry[name]


def get_chat_model() -> BaseChatModel:
    settings = get_settings()
    return _pick(CHAT_PROVIDERS, settings.llm_provider, "chat model")(settings)


def get_embeddings() -> Embeddings:
    settings = get_settings()
    return _pick(EMBEDDING_PROVIDERS, settings.embedding_provider, "embedding")(settings)


def get_reranker() -> Reranker | None:
    """The configured reranker, or None when RAG_RERANKER is "none"."""
    settings = get_settings()
    if settings.reranker == "none":
        return None
    return _pick(RERANKER_PROVIDERS, settings.reranker, "reranker")(settings)


def get_vector_store(
    collection_name: str,
    metadata: dict[str, str | int] | None = None,
    reset: bool = False,
) -> VectorStore:
    """Open a collection, or with reset=True empty and recreate it with `metadata`."""
    settings = get_settings()
    builder = _pick(VECTOR_STORE_PROVIDERS, settings.vector_store_provider, "vector store")
    return builder(settings, collection_name, get_embeddings(), metadata, reset)


def get_collection_metadata(collection_name: str) -> dict | None:
    settings = get_settings()
    reader = _pick(VECTOR_STORE_METADATA_READERS, settings.vector_store_provider, "vector store")
    return reader(settings, collection_name)


def list_indexed_chunks(collection_name: str) -> dict[str, dict]:
    """Chunk ID -> metadata for every stored chunk; used to find what changed since the last index."""
    settings = get_settings()
    reader = _pick(VECTOR_STORE_CHUNK_READERS, settings.vector_store_provider, "vector store")
    return reader(settings, collection_name)


def list_stored_chunk_ids(collection_name: str) -> list[str]:
    """IDs of every stored chunk; tells keyword search whether its index is still current."""
    settings = get_settings()
    reader = _pick(VECTOR_STORE_ID_READERS, settings.vector_store_provider, "vector store")
    return reader(settings, collection_name)


def list_stored_chunks(collection_name: str) -> list[Document]:
    """Every stored chunk with its ID, text, and metadata; used by keyword search."""
    settings = get_settings()
    reader = _pick(VECTOR_STORE_DOCUMENT_READERS, settings.vector_store_provider, "vector store")
    return reader(settings, collection_name)


def add_embedded_chunks(
    collection_name: str, chunks: list[Document], ids: list[str], vectors: list[list[float]]
) -> None:
    """Store chunks under `ids` with precomputed `vectors` (one per chunk), keeping their own text."""
    settings = get_settings()
    writer = _pick(VECTOR_STORE_EMBEDDED_WRITERS, settings.vector_store_provider, "vector store")
    writer(settings, collection_name, chunks, ids, vectors)


def build_filter(filters: dict | None) -> object:
    """Translate metadata filters into the configured store's filter format.

    Each key maps to one value (exact match) or a list of values (any one of them); all keys must match.
    """
    if not filters:
        return None
    settings = get_settings()
    builder = _pick(VECTOR_STORE_FILTER_BUILDERS, settings.vector_store_provider, "vector store")
    return builder(filters)

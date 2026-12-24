"""Provider factories: the only module that knows which concrete model or vector store is used.

Every other module asks for a chat model, embeddings, or a vector store through these
functions and works with LangChain's shared interfaces (`BaseChatModel`, `Embeddings`,
`VectorStore`). Adding a provider means one module in this package (by vendor), its
builder functions in the registries below, and one value in the matching `Literal` in
`settings.py`; callers do not change.
"""

import time
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.vectorstores import VectorStore

from ..errors import LocalRagError, ModelTimeoutError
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

# (errors worth one more try, errors that mean the call timed out), per chat/embedding provider.
ErrorTypes = tuple[tuple[type[BaseException], ...], tuple[type[BaseException], ...]]
MODEL_ERRORS: dict[str, Callable[[], ErrorTypes]] = {
    "ollama": ollama.model_errors,
}

# Names of the models the server has installed; raises ConnectionError when it is unreachable.
INSTALLED_MODEL_READERS: dict[str, Callable[[Settings], set[str]]] = {
    "ollama": ollama.installed_models,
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


# Pause before retrying after a connection error: long enough for a restarting server or a
# network blip, short enough not to matter to a caller who waits seconds for an answer anyway.
RETRY_PAUSE_S = 1.0


def _guarded[T](call: Callable[[], T], errors: ErrorTypes, what: str) -> T:
    """Run one model call: retry connection errors RAG_MODEL_RETRIES times; a timeout becomes ModelTimeoutError."""
    retry, timeout = errors
    retries = get_settings().model_retries
    for attempt in range(retries + 1):
        try:
            return call()
        except timeout as error:
            limit = get_settings().model_timeout
            raise ModelTimeoutError(
                f"The {what} did not answer within {limit:g} s (RAG_MODEL_TIMEOUT). The server may be "
                "overloaded or still loading the model; try again, or raise the limit."
            ) from error
        except retry:
            if attempt == retries:
                raise
            time.sleep(RETRY_PAUSE_S)
    raise AssertionError("unreachable")  # the loop always returns or raises


class GuardedChatModel(BaseChatModel):
    """A provider's chat model with the retry and timeout rules of `_guarded`."""

    inner: BaseChatModel
    error_types: Any

    @property
    def _llm_type(self) -> str:
        return self.inner._llm_type

    def _generate(
        self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        return _guarded(
            lambda: self.inner._generate(messages, stop=stop, run_manager=run_manager, **kwargs),
            self.error_types,
            "chat model",
        )


class GuardedEmbeddings(Embeddings):
    """A provider's embeddings with the retry and timeout rules of `_guarded`."""

    def __init__(self, inner: Embeddings, error_types: ErrorTypes) -> None:
        self.inner = inner
        self.error_types = error_types

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _guarded(lambda: self.inner.embed_documents(texts), self.error_types, "embedding model")

    def embed_query(self, text: str) -> list[float]:
        return _guarded(lambda: self.inner.embed_query(text), self.error_types, "embedding model")


def _error_types(provider: str) -> ErrorTypes:
    reader = MODEL_ERRORS.get(provider)
    return reader() if reader else ((), ())


def get_chat_model() -> BaseChatModel:
    settings = get_settings()
    model = _pick(CHAT_PROVIDERS, settings.llm_provider, "chat model")(settings)
    return GuardedChatModel(inner=model, error_types=_error_types(settings.llm_provider))


def get_embeddings() -> Embeddings:
    settings = get_settings()
    embeddings = _pick(EMBEDDING_PROVIDERS, settings.embedding_provider, "embedding")(settings)
    return GuardedEmbeddings(embeddings, _error_types(settings.embedding_provider))


def missing_models() -> list[str]:
    """The configured chat and embedding models that the model server does not have.

    Raises ConnectionError when the server cannot be reached.
    """
    settings = get_settings()
    needed: dict[str, list[str]] = {}
    needed.setdefault(settings.llm_provider, []).append(settings.chat_model)
    needed.setdefault(settings.embedding_provider, []).append(settings.embedding_model)
    missing = []
    for provider, models in needed.items():
        installed = _pick(INSTALLED_MODEL_READERS, provider, "model")(settings)
        missing += [model for model in models if model not in installed]
    return missing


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

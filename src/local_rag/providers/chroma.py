"""Chroma provider: local persistent vector store.

A vector-store builder receives the collection name, the embeddings to use, optional
collection metadata, and `reset`. With reset=True the collection is emptied and
recreated with that metadata (used by indexing); otherwise it is opened as-is.
"""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from ..settings import Settings


def vector_store(
    settings: Settings,
    collection_name: str,
    embeddings: Embeddings,
    metadata: dict[str, str | int] | None,
    reset: bool,
) -> VectorStore:
    from langchain_chroma import Chroma

    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_metadata=metadata,
    )
    if reset:
        # Delete and recreate: drops old chunks and applies the new metadata.
        store.reset_collection()
    return store


def collection_metadata(settings: Settings, collection_name: str) -> dict | None:
    """Stored metadata of an existing collection, or None if it does not exist."""
    import chromadb

    if not Path(settings.chroma_dir).exists():
        return None
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    if collection_name not in {collection.name for collection in client.list_collections()}:
        return None
    return dict(client.get_collection(collection_name).metadata or {})


def indexed_chunks(settings: Settings, collection_name: str) -> dict[str, dict]:
    """Chunk ID -> chunk metadata for every chunk in a collection (empty if it does not exist)."""
    import chromadb

    if collection_metadata(settings, collection_name) is None:
        return {}
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    stored = client.get_collection(collection_name).get(include=["metadatas"])
    return {chunk_id: dict(meta or {}) for chunk_id, meta in zip(stored["ids"], stored["metadatas"], strict=True)}


def stored_chunk_ids(settings: Settings, collection_name: str) -> list[str]:
    """IDs of every chunk in a collection (empty if it does not exist); cheaper than the chunks."""
    import chromadb

    if collection_metadata(settings, collection_name) is None:
        return []
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return list(client.get_collection(collection_name).get(include=[])["ids"])


def stored_chunks(settings: Settings, collection_name: str) -> list[Document]:
    """Every chunk of a collection with its ID, text, and metadata (empty if it does not exist)."""
    import chromadb

    if collection_metadata(settings, collection_name) is None:
        return []
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    stored = client.get_collection(collection_name).get(include=["documents", "metadatas"])
    return [
        Document(id=chunk_id, page_content=text or "", metadata=dict(meta or {}))
        for chunk_id, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"], strict=True)
    ]


def add_embedded_chunks(
    settings: Settings, collection_name: str, chunks: list[Document], ids: list[str], vectors: list[list[float]]
) -> None:
    """Store chunks with embeddings computed by the caller (from text other than the chunk's own)."""
    import chromadb

    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    client.get_collection(collection_name).upsert(
        ids=ids,
        embeddings=vectors,
        documents=[chunk.page_content for chunk in chunks],
        metadatas=[dict(chunk.metadata) for chunk in chunks],
    )


def build_filter(filters: dict) -> dict | None:
    """Filters in Chroma's `where` syntax: a value matches exactly, a list matches any of its values."""
    if not filters:
        return None
    conditions = [{key: {"$in": value} if isinstance(value, list) else value} for key, value in filters.items()]
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}

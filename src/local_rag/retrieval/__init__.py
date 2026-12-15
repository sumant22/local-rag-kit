"""Query pipeline, retrieval half: find the chunks that best match a question.

Retrieval methods are registered by name with `register_retriever()`: "vector"
(embedding similarity), "keyword" (BM25), and "hybrid" (both, merged by reciprocal rank
fusion). An index profile may name its method (`retrieval = "hybrid"`); otherwise
RAG_RETRIEVAL_METHOD applies. A method receives the question, the number of chunks
wanted, the index name, and metadata filters (a value, or a list = any of these values), and
returns chunks best first.

With a reranker configured (RAG_RERANKER), the method supplies RAG_RERANK_CANDIDATES
chunks and the reranker's order decides which k are returned.
"""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from ..errors import LocalRagError
from ..indexes import EMBEDDING_MODEL_KEY, EMBEDDING_PROVIDER_KEY, get_index, reindex_hint
from ..providers import Reranker, build_filter, get_collection_metadata, get_reranker
from ..providers import get_vector_store as open_store
from ..settings import get_settings
from .keyword import keyword_index, reciprocal_rank_fusion

FilterValue = str | int | float | bool
# Each key: one value (exact match) or a list (any one of them); all keys must match.
Filters = dict[str, FilterValue | list[FilterValue]] | None
Retriever = Callable[[str, int, str, Filters], list[Document]]
_RETRIEVERS: dict[str, Retriever] = {}


def register_retriever(name: str, retriever: Retriever) -> None:
    """Make `retriever` available as retrieval method `name`; replaces an earlier one with that name."""
    if not name or not name.replace("_", "").isalnum():
        raise LocalRagError(f"Retrieval method name '{name}' may contain only letters, digits, and underscores.")
    _RETRIEVERS[name] = retriever


def retrieval_methods() -> tuple[str, ...]:
    return tuple(_RETRIEVERS)


def retrieval_method(version: str) -> str:
    """The method an index uses: its own `retrieval`, else RAG_RETRIEVAL_METHOD."""
    method = get_index(version).retrieval or get_settings().retrieval_method
    if method not in _RETRIEVERS:
        raise LocalRagError(
            f"Unknown retrieval method '{method}' for index '{version}'. Choose one of: {', '.join(_RETRIEVERS)}."
        )
    return method


def retrieval_signature(version: str) -> str:
    """The method and the settings that change its ranking, recorded with eval results."""
    settings = get_settings()
    method = retrieval_method(version)
    bm25 = f"k1={settings.bm25_k1},b={settings.bm25_b}"
    if method == "keyword":
        signature = f"keyword({bm25})"
    elif method == "hybrid":
        signature = f"hybrid(candidates={settings.hybrid_candidates},rrf_k={settings.rrf_k},{bm25})"
    else:
        signature = method
    if settings.reranker != "none":
        signature += f"+rerank({settings.reranker}/{settings.reranker_model},candidates={settings.rerank_candidates})"
    return signature


def get_vector_store(version: str | None = None) -> VectorStore:
    settings = get_settings()
    version = settings.default_collection_version if version is None else version
    return open_store(get_index(version).collection)


def check_embedding_compatibility(version: str) -> None:
    """Refuse to use an index that was built with a different embedding model.

    Indexes built before the embedding model was recorded carry no record and are
    accepted; re-index them to enable this check.
    """
    settings = get_settings()
    metadata = get_collection_metadata(get_index(version).collection) or {}
    built_with = (metadata.get(EMBEDDING_PROVIDER_KEY), metadata.get(EMBEDDING_MODEL_KEY))
    if built_with == (None, None):
        return
    configured = (settings.embedding_provider, settings.embedding_model)
    if built_with != configured:
        raise LocalRagError(
            f"Index version '{version}' was built with embeddings {built_with[0]}/{built_with[1]}, "
            f"but the configured embeddings are {configured[0]}/{configured[1]}. Vectors from "
            f"different embedding models cannot be compared. Re-index with `{reindex_hint(version)}` "
            "or set RAG_EMBEDDING_PROVIDER / RAG_EMBEDDING_MODEL back."
        )


def parse_filters(pairs: list[str] | None) -> dict[str, str | int | list[str | int]]:
    """Turn ["department=claims", "page=2"] into {"department": "claims", "page": 2}.

    Whole numbers become integers so they match numeric metadata such as `page`. A key given
    more than once matches any of its values: ["page=2", "page=3"] -> {"page": [2, 3]}.
    """
    filters: dict[str, str | int | list[str | int]] = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise LocalRagError(f"Filter '{pair}' must look like key=value, e.g. department=claims.")
        key, value = key.strip(), value.strip()
        parsed = int(value) if value.lstrip("-").isdigit() else value
        if key not in filters:
            filters[key] = parsed
        else:
            earlier = filters[key]
            filters[key] = [*(earlier if isinstance(earlier, list) else [earlier]), parsed]
    return filters


def describe_filters(filters: dict) -> str:
    """E.g. 'department=hr|all, page=2' for messages."""
    return ", ".join(
        f"{key}={'|'.join(map(str, value)) if isinstance(value, list) else value}" for key, value in filters.items()
    )


def retrieve_documents(
    question: str,
    k: int | None = None,
    version: str | None = None,
    filters: Filters = None,
) -> list[Document]:
    settings = get_settings()
    k = settings.retrieve_k if k is None else k
    version = settings.default_collection_version if version is None else version
    get_index(version)  # unknown index names fail here with the list of known ones
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not question.strip():
        raise LocalRagError("Enter a question to retrieve evidence.")
    if not settings.chroma_dir.exists():
        raise LocalRagError(f"No local index found in {settings.chroma_dir}. Run `{reindex_hint(version)}` first.")
    method = retrieval_method(version)
    if method != "keyword":
        check_embedding_compatibility(version)
    reranker = get_reranker()
    wanted = max(k, settings.rerank_candidates) if reranker else k
    documents = _RETRIEVERS[method](question, wanted, version, filters)
    if reranker and documents:
        documents = rerank(question, documents, reranker)[:k]
    if not documents:
        if filters:
            raise LocalRagError(f"No chunks in index version '{version}' match the filter {describe_filters(filters)}.")
        if method == "keyword":
            raise LocalRagError(f"No chunk in index version '{version}' contains a word of the question.")
        raise LocalRagError(f"Index version '{version}' has no chunks. Run `{reindex_hint(version)}` first.")
    return documents


def rerank(question: str, documents: list[Document], reranker: Reranker) -> list[Document]:
    """Documents ordered by the reranker's score, best first; ties keep the retrieval order."""
    scores = reranker(question, [document.page_content for document in documents])
    if len(scores) != len(documents):
        raise LocalRagError(f"The reranker returned {len(scores)} scores for {len(documents)} chunks.")
    order = sorted(range(len(documents)), key=lambda i: -scores[i])
    return [documents[i] for i in order]


def vector_search(question: str, k: int, version: str, filters: Filters) -> list[Document]:
    return get_vector_store(version).similarity_search(question, k=k, filter=build_filter(filters))


def keyword_search(question: str, k: int, version: str, filters: Filters) -> list[Document]:
    settings = get_settings()
    index = keyword_index(get_index(version).collection, settings.bm25_k1, settings.bm25_b)
    return index.search(question, k, filters)


def hybrid_search(question: str, k: int, version: str, filters: Filters) -> list[Document]:
    """Vector and keyword candidates merged by reciprocal rank fusion, best k kept."""
    settings = get_settings()
    candidates = max(k, settings.hybrid_candidates)
    rankings = [
        vector_search(question, candidates, version, filters),
        keyword_search(question, candidates, version, filters),
    ]
    return reciprocal_rank_fusion(rankings, settings.rrf_k)[:k]


register_retriever("vector", vector_search)
register_retriever("keyword", keyword_search)
register_retriever("hybrid", hybrid_search)

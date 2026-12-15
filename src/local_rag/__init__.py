"""local-rag: a local-first RAG starter kit.

This module is the public API. Client code, notebooks, and plugins import from here
(`from local_rag import index_documents`); the module layout below it may change between
versions, these names only change with a note in CHANGELOG.md.
"""

from .chunkers import chunking_strategies, register_chunker, split_documents
from .cleaning import strip_headers_footers
from .contracts import check_chunker, check_loader
from .errors import LocalRagError
from .evaluation import (
    BaselineCheck,
    RetrievalReport,
    compare_with_baseline,
    load_baseline,
    load_eval_set,
    run_eval,
    run_retrieval_eval,
    save_baseline,
)
from .generation import Answer, Citation, Prompt, answer_question, answer_with_citations, generate_answer, load_prompt
from .indexes import IndexProfile, get_index, index_names, load_index_profiles
from .ingestion import IndexReport, discover_files, index_documents, load_documents
from .loaders import load_file, register_loader, supported_suffixes
from .plugins import load_plugins
from .providers import get_chat_model, get_embeddings
from .retrieval import parse_filters, register_retriever, retrieval_methods, retrieve_documents
from .settings import Settings, get_settings

__all__ = [
    "BaselineCheck",
    "IndexProfile",
    "IndexReport",
    "LocalRagError",
    "Answer",
    "Citation",
    "Prompt",
    "Settings",
    "answer_question",
    "answer_with_citations",
    "check_chunker",
    "check_loader",
    "compare_with_baseline",
    "chunking_strategies",
    "discover_files",
    "generate_answer",
    "get_chat_model",
    "get_embeddings",
    "get_index",
    "get_settings",
    "index_documents",
    "index_names",
    "load_baseline",
    "load_documents",
    "load_eval_set",
    "load_index_profiles",
    "load_plugins",
    "load_prompt",
    "load_file",
    "parse_filters",
    "register_chunker",
    "register_retriever",
    "retrieval_methods",
    "register_loader",
    "retrieve_documents",
    "run_eval",
    "run_retrieval_eval",
    "RetrievalReport",
    "save_baseline",
    "split_documents",
    "strip_headers_footers",
    "supported_suffixes",
]

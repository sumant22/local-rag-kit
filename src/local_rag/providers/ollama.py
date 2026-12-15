"""Ollama provider: local chat model and embeddings."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from ..settings import Settings


def chat_model(settings: Settings) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_base_url,
        temperature=settings.chat_temperature,
        num_ctx=settings.chat_num_ctx,
    )


def embeddings(settings: Settings) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)

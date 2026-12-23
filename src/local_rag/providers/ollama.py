"""Ollama provider: local chat model and embeddings, and what the server has installed."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from ..settings import Settings

# Readiness asks only for the model list, which answers in milliseconds when the server is up;
# a short limit keeps a health probe from hanging on a stuck server.
LIST_TIMEOUT_S = 5.0


def model_errors() -> tuple[tuple[type[BaseException], ...], tuple[type[BaseException], ...]]:
    """(errors worth a retry: server briefly unreachable, errors that mean a timeout)."""
    import httpx

    # The client turns a refused connection into ConnectionError; timeouts stay httpx errors.
    return (ConnectionError,), (httpx.TimeoutException,)


def chat_model(settings: Settings) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_base_url,
        temperature=settings.chat_temperature,
        num_ctx=settings.chat_num_ctx,
        keep_alive=settings.ollama_keep_alive_seconds,
        client_kwargs={"timeout": settings.model_timeout},
    )


def embeddings(settings: Settings) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
        keep_alive=settings.ollama_keep_alive_seconds,
        client_kwargs={"timeout": settings.model_timeout},
    )


def installed_models(settings: Settings) -> set[str]:
    """Names of the models on the server, with and without the ":latest" tag.

    Raises ConnectionError when the server cannot be reached.
    """
    import httpx
    from ollama import Client

    try:
        listed = Client(host=settings.ollama_base_url, timeout=LIST_TIMEOUT_S).list()
    except httpx.TimeoutException as error:
        raise ConnectionError("The model server did not answer within 5 s.") from error
    names = {model.model for model in listed.models if model.model}
    return names | {name.removesuffix(":latest") for name in names}

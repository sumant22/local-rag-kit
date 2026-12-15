"""FastEmbed provider: local ONNX cross-encoder for reranking (optional extra `rerank`)."""

from collections.abc import Callable, Sequence
from functools import lru_cache

from ..errors import LocalRagError
from ..settings import Settings


@lru_cache(maxsize=2)
def _cross_encoder(model: str) -> object:
    # Loading takes about a second (minutes on first use while the model downloads), so
    # one instance per model is kept for the life of the process.
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError as error:
        raise LocalRagError(
            "RAG_RERANKER=fastembed needs the optional 'rerank' dependencies: run `uv sync --extra rerank`."
        ) from error
    try:
        return TextCrossEncoder(model_name=model)
    except ValueError as error:  # unknown model name
        raise LocalRagError(f"Reranker model '{model}' is not available in FastEmbed: {error}") from error


def reranker(settings: Settings) -> Callable[[str, Sequence[str]], list[float]]:
    model = settings.reranker_model

    def score(question: str, texts: Sequence[str]) -> list[float]:
        return [float(value) for value in _cross_encoder(model).rerank(question, list(texts))]

    return score

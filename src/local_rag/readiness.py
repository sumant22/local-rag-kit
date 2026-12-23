"""Readiness: can this installation answer questions right now?

Three checks, each with a short reason: the model server answers, it has the configured
chat and embedding models, and the default index is built with the configured embeddings.
The API serves them at /ready (503 when one fails) and the CLI prints them with `check`.
Liveness (/health) stays separate and cheap: a server can be alive but not ready, for
example while models download.
"""

from dataclasses import dataclass

from .errors import LocalRagError
from .indexes import get_index, reindex_hint
from .providers import get_collection_metadata, missing_models
from .retrieval import check_embedding_compatibility
from .settings import get_settings


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Readiness:
    checks: tuple[Check, ...]

    @property
    def ready(self) -> bool:
        return all(check.ok for check in self.checks)


def check_readiness() -> Readiness:
    """Run every check; never raises, so a probe always gets an answer."""
    return Readiness((*_model_checks(), _index_check()))


def _model_checks() -> tuple[Check, Check]:
    settings = get_settings()
    wanted = f"{settings.chat_model}, {settings.embedding_model}"
    try:
        missing = missing_models()
    except ConnectionError:
        server = Check("model_server", False, "cannot be reached; check that it is running (RAG_OLLAMA_BASE_URL)")
        return server, Check("models", False, f"not checked: the model server is unreachable ({wanted})")
    # Any other failure is reported, not raised: readiness must answer even when the server misbehaves.
    except Exception as error:
        server = Check("model_server", False, f"answered with an error: {error}")
        return server, Check("models", False, f"not checked: the model server failed ({wanted})")
    server = Check("model_server", True, f"reachable ({settings.llm_provider})")
    if missing:
        return server, Check("models", False, f"missing: {', '.join(missing)}; download them (ollama pull <name>)")
    return server, Check("models", True, f"installed: {wanted}")


def _index_check() -> Check:
    version = get_settings().default_collection_version
    try:
        collection = get_index(version).collection
        if get_collection_metadata(collection) is None:
            return Check("index", False, f"default index '{version}' is not built; run `{reindex_hint(version)}`")
        check_embedding_compatibility(version)
    except LocalRagError as error:
        return Check("index", False, str(error))
    return Check("index", True, f"default index '{version}' is built")

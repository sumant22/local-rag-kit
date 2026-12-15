"""HTTP interface: the same query pipeline as the CLI, served with FastAPI.

Install with `uv sync --extra api`, start with `local-rag serve`. Endpoints:

    GET  /          demo page (demo.html): a question box that calls /ask
    GET  /health    the service is up and its configuration loaded
    GET  /indexes   the indexes that can be searched (from the indexes file)
    POST /ask       {question, version?, k?, filters?} -> answer, abstained, citations, query_id
    POST /feedback  {query_id, rating: "up" | "down", comment?} -> 204; stored in the query log

Access (access.py): with RAG_API_KEYS set, /indexes, /ask, and /feedback need an X-API-Key
header, and /ask searches only the chunks the key's role may see. Without keys the API is open,
so the server listens on 127.0.0.1 by default (RAG_API_HOST). / and /health are always open.

Indexing stays a CLI command: it is long-running and must not be open to every caller.
"""

import logging
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader
from ollama import ResponseError
from pydantic import BaseModel, Field, field_validator

from .access import Role, load_api_keys, load_roles, restrict_filters, role_for_key
from .errors import AccessDeniedError, LocalRagError
from .generation import answer_with_citations
from .indexes import load_index_profiles
from .plugins import load_plugins
from .querylog import Rating, log_feedback, log_query
from .settings import get_settings

Filter = str | int | float | bool
DEMO_PAGE = Path(__file__).with_name("demo.html")
API_KEY_HEADER = "X-API-Key"
logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, description="The question to answer from the documents.")
    version: str | None = Field(default=None, description="Index to search; default RAG_DEFAULT_COLLECTION_VERSION.")
    k: int | None = Field(default=None, ge=1, description="Passages sent to the answer model; default RAG_ANSWER_K.")
    filters: dict[str, Filter | list[Filter]] | None = Field(
        default=None,
        description='Metadata filters: a value, or a list for any of these values, e.g. {"department": ["hr", "all"]}.',
    )

    @field_validator("filters")
    @classmethod
    def _lists_not_empty(cls, filters: dict | None) -> dict | None:
        for key, value in (filters or {}).items():
            if isinstance(value, list) and not value:
                raise ValueError(f"filter '{key}' has an empty list; give at least one value")
        return filters


class CitationOut(BaseModel):
    number: int
    source: str
    page: int | None
    section: str | None
    label: str


class AskResponse(BaseModel):
    answer: str
    # True when the model said the passages do not contain the answer; the citations are
    # then the passages searched, not evidence for the answer.
    abstained: bool
    version: str
    citations: list[CitationOut]
    # Pass to /feedback; None when the query log is off (RAG_QUERY_LOG) or could not be written.
    query_id: str | None
    # Answer text that came only from a passage addressed to the model (RAG_INJECTION_GUARD);
    # a client should warn the user when it is not empty.
    injection_flags: list[str] = []


class FeedbackRequest(BaseModel):
    query_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="The query_id returned by /ask.")
    rating: Rating
    comment: str | None = Field(default=None, max_length=2000, description='Stored only when RAG_QUERY_LOG="full".')


class IndexOut(BaseModel):
    name: str
    description: str
    default: bool


class Health(BaseModel):
    status: str
    version: str
    chat_model: str
    embedding_model: str


def _package_version() -> str:
    try:
        return version("local-rag")
    except PackageNotFoundError:
        return "unknown"


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": message})


def create_app() -> FastAPI:
    """Build the app; settings, plugins, roles, and keys load here so a bad configuration fails at start-up."""
    settings = get_settings()
    load_plugins()
    # Roles are read only when keys are set: an open API needs no access file.
    keys = load_api_keys(load_roles()) if settings.api_keys.get_secret_value().strip() else {}
    if not keys:
        logger.warning("No API keys set (RAG_API_KEYS): anyone who can reach the server can query all documents.")
    app = FastAPI(title="local-rag", version=_package_version())

    # auto_error=False: a missing key is answered by caller_role, with the same message as a wrong one.
    api_key = APIKeyHeader(name=API_KEY_HEADER, auto_error=False, description="Needed when RAG_API_KEYS is set.")

    def caller_role(key: Annotated[str | None, Security(api_key)]) -> Role | None:
        """The caller's role; None when the API is open (no keys configured)."""
        if not keys:
            return None
        role = role_for_key(key, keys)
        if role is None:
            raise HTTPException(status_code=401, detail=f"Missing or unknown API key (header {API_KEY_HEADER}).")
        return role

    @app.exception_handler(AccessDeniedError)
    def access_denied(request: Request, error: AccessDeniedError) -> JSONResponse:
        return _error(403, str(error))

    # Library errors describe what the caller asked for that cannot be done (unknown index,
    # no matching chunks, index not built), so they become 400 with the same message as the CLI.
    @app.exception_handler(LocalRagError)
    def library_error(request: Request, error: LocalRagError) -> JSONResponse:
        return _error(400, str(error))

    @app.exception_handler(ConnectionError)
    def model_server_down(request: Request, error: ConnectionError) -> JSONResponse:
        return _error(503, "The model server (Ollama) cannot be reached. Check that it is running.")

    @app.exception_handler(ResponseError)
    def model_server_error(request: Request, error: ResponseError) -> JSONResponse:
        if error.status_code == 404:
            return _error(503, f"The model server is missing a required model ({error.error}).")
        return _error(502, f"The model server returned an error: {error.error}")

    demo_page = DEMO_PAGE.read_text(encoding="utf-8")

    # Kept out of the OpenAPI schema: it is a page for people, not an endpoint for programs.
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo() -> str:
        return demo_page

    @app.get("/health")
    def health() -> Health:
        settings = get_settings()
        return Health(
            status="ok",
            version=_package_version(),
            chat_model=settings.chat_model,
            embedding_model=settings.embedding_model,
        )

    @app.get("/indexes", dependencies=[Depends(caller_role)])
    def indexes() -> list[IndexOut]:
        default = get_settings().default_collection_version
        return [
            IndexOut(name=name, description=profile.description, default=name == default)
            for name, profile in load_index_profiles().items()
        ]

    # A plain `def`: FastAPI runs it in a worker thread, so a slow answer does not block other requests.
    @app.post("/ask")
    def ask(request: AskRequest, role: Annotated[Role | None, Depends(caller_role)]) -> AskResponse:
        settings = get_settings()
        chosen = request.version or settings.default_collection_version
        k = request.k or settings.answer_k
        # The role's filters always apply at retrieval; the caller's can only narrow them.
        filters = request.filters if role is None or role.all_documents else restrict_filters(request.filters, role)
        started = time.perf_counter()
        answer = answer_with_citations(request.question, version=chosen, k=k, filters=filters)
        query_id = log_query(
            interface="api",
            role=role.name if role else None,
            version=chosen,
            k=k,
            filters=request.filters,
            question=request.question,
            answer=answer.text,
            abstained=answer.abstained,
            retrieved=answer.chunk_ids,
            sources=answer.sources,
            latency_s=time.perf_counter() - started,
            injection_flags=answer.injection_flags,
        )
        return AskResponse(
            answer=answer.text,
            abstained=answer.abstained,
            version=chosen,
            citations=[
                CitationOut(number=c.number, source=c.source, page=c.page, section=c.section, label=c.label())
                for c in answer.citations
            ],
            query_id=query_id,
            injection_flags=list(answer.injection_flags),
        )

    @app.post("/feedback", status_code=204, dependencies=[Depends(caller_role)])
    def feedback(request: FeedbackRequest) -> Response:
        log_feedback(request.query_id, request.rating, request.comment)
        return Response(status_code=204)

    return app

"""HTTP interface: the same query pipeline as the CLI, served with FastAPI.

Install with `uv sync --extra api`, start with `local-rag serve`. Endpoints:

    GET  /          demo page (demo.html): a question box that calls /ask
    GET  /health    the service is up and its configuration loaded (liveness; cheap)
    GET  /ready     model server reachable, models installed, default index built (503 if not)
    GET  /indexes   the indexes that can be searched (from the indexes file)
    POST /ask       {question, version?, k?, filters?} -> answer, abstained, citations, query_id
    POST /feedback  {query_id, rating: "up" | "down", comment?} -> 204; stored in the query log

Access (access.py): once any key exists (shared role keys in RAG_API_KEYS, or personal keys
in the users file from `local-rag keys add`), /indexes, /ask, and /feedback need an X-API-Key
header, and /ask searches only the chunks the key's role may see. Without keys the API is open,
so the server listens on 127.0.0.1 by default (RAG_API_HOST). /, /health, and /ready are always open.

Input limits: a request body over RAG_MAX_REQUEST_BYTES is refused with 413 before it is
parsed; a question over RAG_MAX_QUESTION_CHARS or a k over RAG_MAX_ANSWER_K with 422.

Indexing stays a CLI command: it is long-running and must not be open to every caller.
"""

import logging
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import APIKeyHeader
from ollama import ResponseError
from pydantic import BaseModel, Field, field_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .access import Caller, Credentials, load_api_keys, load_roles, restrict_filters
from .errors import AccessDeniedError, InputLimitError, LocalRagError, ModelTimeoutError
from .generation import answer_with_citations
from .indexes import load_index_profiles
from .plugins import load_plugins
from .querylog import Rating, log_failure, log_feedback, log_query
from .readiness import check_readiness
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


class CheckOut(BaseModel):
    name: str
    ok: bool
    detail: str


class Ready(BaseModel):
    status: Literal["ready", "not ready"]
    checks: list[CheckOut]


def _package_version() -> str:
    try:
        return version("local-rag")
    except PackageNotFoundError:
        return "unknown"


def _failure_kind(error: Exception) -> str:
    """The kind of failure recorded in the query log for a question that got no answer."""
    if isinstance(error, ModelTimeoutError):
        return "model_timeout"
    if isinstance(error, InputLimitError):
        return "input_limit"
    if isinstance(error, ConnectionError):
        return "model_unreachable"
    if isinstance(error, ResponseError):
        return "model_missing" if error.status_code == 404 else "model_error"
    if isinstance(error, LocalRagError):
        return "request_error"
    return "internal_error"


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": message})


class RequestSizeLimit:
    """Refuse request bodies over `max_bytes` with 413, before the app parses them.

    The body is read here, not in the app: FastAPI reports any error raised while it reads
    a body as a generic 400. A Content-Length over the limit is refused without reading;
    a body without one (chunked) is counted as it arrives and dropped once it is too large.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            await self._too_large(scope, receive, send)
            return
        parts: list[bytes] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return  # the client went away; nothing to answer
            body = message.get("body", b"")
            size += len(body)
            if size > self.max_bytes:
                await self._too_large(scope, receive, send)
                return
            parts.append(body)
            if not message.get("more_body", False):
                break
        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()  # after the body: wait for a disconnect as usual
            replayed = True
            return {"type": "http.request", "body": b"".join(parts), "more_body": False}

        await self.app(scope, replay, send)

    async def _too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        message = f"The request body is larger than {self.max_bytes:,} bytes (RAG_MAX_REQUEST_BYTES)."
        await _error(413, message)(scope, receive, send)


def create_app() -> FastAPI:
    """Build the app; settings, plugins, roles, and keys load here so a bad configuration fails at start-up."""
    settings = get_settings()
    load_plugins()
    # Roles are read only when some key may need them: an open API needs no access file.
    shared = bool(settings.api_keys.get_secret_value().strip())
    roles = load_roles() if shared or settings.api_users_file.is_file() else None
    credentials = Credentials(roles, load_api_keys(roles) if shared else {}, settings.api_users_file)
    if credentials.is_open:
        logger.warning(
            "No API keys set (RAG_API_KEYS or `local-rag keys add`): anyone who can reach the server can "
            "query all documents."
        )
    app = FastAPI(title="local-rag", version=_package_version())
    app.add_middleware(RequestSizeLimit, max_bytes=settings.max_request_bytes)

    # auto_error=False: a missing key is answered by caller_role, with the same message as a wrong one.
    api_key = APIKeyHeader(name=API_KEY_HEADER, auto_error=False, description="Needed when RAG_API_KEYS is set.")

    def caller_of(key: Annotated[str | None, Security(api_key)]) -> Caller | None:
        """Who is calling; None when the API is open (no keys of either kind exist)."""
        if credentials.is_open:
            return None
        caller = credentials.caller(key)
        if caller is None:
            raise HTTPException(status_code=401, detail=f"Missing or unknown API key (header {API_KEY_HEADER}).")
        return caller

    @app.exception_handler(AccessDeniedError)
    def access_denied(request: Request, error: AccessDeniedError) -> JSONResponse:
        return _error(403, str(error))

    @app.exception_handler(ModelTimeoutError)
    def model_timeout(request: Request, error: ModelTimeoutError) -> JSONResponse:
        return _error(504, str(error))

    @app.exception_handler(InputLimitError)
    def input_too_large(request: Request, error: InputLimitError) -> JSONResponse:
        return _error(422, str(error))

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

    # Open like /health: load balancers and Docker probe it without a key. It names models and
    # the default index, which /health already reveals, but no documents.
    @app.get("/ready", responses={503: {"model": Ready, "description": "Not ready; see the failed checks."}})
    def ready(response: Response) -> Ready:
        readiness = check_readiness()
        if not readiness.ready:
            response.status_code = 503
        return Ready(
            status="ready" if readiness.ready else "not ready",
            checks=[CheckOut(name=c.name, ok=c.ok, detail=c.detail) for c in readiness.checks],
        )

    @app.get("/indexes", dependencies=[Depends(caller_of)])
    def indexes() -> list[IndexOut]:
        default = get_settings().default_collection_version
        return [
            IndexOut(name=name, description=profile.description, default=name == default)
            for name, profile in load_index_profiles().items()
        ]

    # A plain `def`: FastAPI runs it in a worker thread, so a slow answer does not block other requests.
    @app.post("/ask")
    def ask(request: AskRequest, caller: Annotated[Caller | None, Depends(caller_of)]) -> AskResponse:
        settings = get_settings()
        chosen = request.version or settings.default_collection_version
        k = request.k or settings.answer_k
        # The role's filters always apply at retrieval; the caller's can only narrow them.
        role = caller.role if caller else None
        filters = request.filters if role is None or role.all_documents else restrict_filters(request.filters, role)
        started = time.perf_counter()
        try:
            answer = answer_with_citations(request.question, version=chosen, k=k, filters=filters)
        except Exception as error:
            log_failure(
                interface="api",
                role=role.name if role else None,
                user=caller.user if caller else None,
                version=chosen,
                k=k,
                filters=request.filters,
                question=request.question,
                error=_failure_kind(error),
                latency_s=time.perf_counter() - started,
            )
            raise
        query_id = log_query(
            interface="api",
            role=role.name if role else None,
            user=caller.user if caller else None,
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

    @app.post("/feedback", status_code=204)
    def feedback(request: FeedbackRequest, caller: Annotated[Caller | None, Depends(caller_of)]) -> Response:
        log_feedback(request.query_id, request.rating, request.comment, user=caller.user if caller else None)
        return Response(status_code=204)

    return app

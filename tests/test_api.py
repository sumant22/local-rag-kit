"""HTTP API: same answers as the library, library errors as HTTP errors. Offline (model replaced)."""

import pytest
from langchain_core.documents import Document

pytest.importorskip("fastapi", reason="needs the api extra: uv sync --extra api")

from fastapi.testclient import TestClient  # noqa: E402
from ollama import ResponseError  # noqa: E402

from local_rag import answer_with_citations, generation  # noqa: E402
from local_rag.api import create_app  # noqa: E402
from local_rag.cli import build_parser  # noqa: E402
from local_rag.settings import get_settings  # noqa: E402

PASSAGES = [
    Document("a", metadata={"source": "p530.pdf", "chunk": 0, "page": 12, "section": "MCCs"}),
    Document("b", metadata={"source": "handbook.md", "chunk": 3}),
]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace retrieval and the answer model; record what the pipeline was asked."""
    seen: list[dict] = []

    def retrieve(question, k, version, filters):
        seen.append({"question": question, "k": k, "version": version, "filters": filters})
        return PASSAGES

    monkeypatch.setattr(generation, "retrieve_documents", retrieve)
    monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: "Twelve hours.")
    return seen


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def test_demo_page_is_served_and_calls_the_api(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert all(call in page for call in ('"/ask"', '"/indexes"', '"/health"'))


def test_demo_page_never_inserts_server_text_as_html(client: TestClient):
    """Answers and document text are untrusted: the page may only set textContent."""
    page = client.get("/").text
    for unsafe in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "<script src",
        "http://",
        "https://",
    ):
        assert unsafe not in page, f"demo page uses {unsafe}"


def test_health_reports_version_and_models(client: TestClient):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chat_model"] == get_settings().chat_model


def test_indexes_lists_the_profiles_and_marks_the_default(client: TestClient, configure):
    configure(default_collection_version="v2")
    body = TestClient(create_app()).get("/indexes").json()
    assert [index["name"] for index in body][:3] == ["v1", "v2", "v3"]
    assert [index["name"] for index in body if index["default"]] == ["v2"]


def test_ask_returns_what_the_library_returns(client: TestClient, calls: list[dict]):
    response = client.post("/ask", json={"question": "How long?", "version": "v2", "k": 2, "filters": {"page": 12}})
    assert response.status_code == 200
    body = response.json()
    expected = answer_with_citations("How long?", version="v2", k=2, filters={"page": 12})
    assert body["answer"] == expected.text
    assert body["abstained"] is False
    assert body["version"] == "v2"
    assert body["citations"] == [
        {"number": c.number, "source": c.source, "page": c.page, "section": c.section, "label": c.label()}
        for c in expected.citations
    ]
    assert calls[0] == {"question": "How long?", "k": 2, "version": "v2", "filters": {"page": 12}}


def test_ask_uses_the_default_index_and_k(client: TestClient, calls: list[dict]):
    body = client.post("/ask", json={"question": "How long?"}).json()
    settings = get_settings()
    assert body["version"] == settings.default_collection_version
    assert (calls[0]["version"], calls[0]["k"]) == (settings.default_collection_version, settings.answer_k)


def test_library_errors_become_400_with_the_message(client: TestClient, calls: list[dict]):
    response = client.post("/ask", json={"question": "How long?", "version": "nope"})
    assert response.status_code == 400
    assert "Unknown index version 'nope'" in response.json()["detail"]


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "q", "k": 0}, {"k": 1}])
def test_invalid_requests_are_rejected_before_the_pipeline(client: TestClient, calls: list[dict], payload):
    assert client.post("/ask", json=payload).status_code == 422
    assert calls == []


@pytest.mark.parametrize(
    ("error", "status", "text"),
    [
        (ConnectionError("refused"), 503, "cannot be reached"),
        (ResponseError("model 'x' not found", 404), 503, "missing a required model"),
        (ResponseError("overloaded", 500), 502, "returned an error"),
    ],
)
def test_model_server_problems_become_5xx(client: TestClient, monkeypatch: pytest.MonkeyPatch, error, status, text):
    def fail(question, k, version, filters):
        raise error

    monkeypatch.setattr(generation, "retrieve_documents", fail)
    response = client.post("/ask", json={"question": "How long?"})
    assert response.status_code == status
    assert text in response.json()["detail"]


def test_serve_defaults_come_from_settings(configure):
    settings = configure(api_host="0.0.0.0", api_port=9001)
    args = build_parser(settings).parse_args(["serve"])
    assert (args.host, args.port) == ("0.0.0.0", 9001)
    assert build_parser(settings).parse_args(["serve", "--port", "8080"]).port == 8080

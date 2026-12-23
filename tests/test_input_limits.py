"""Input limits: oversized questions, k, and request bodies are refused before retrieval or the model."""

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag import LocalRagError, answer_with_citations, cli, generation
from local_rag.evaluation import load_eval_set
from local_rag.settings import PROJECT_ROOT, get_settings

PASSAGES = [Document("a", metadata={"source": "handbook.md", "chunk": 0})]
EVAL_SETS = sorted(Path(PROJECT_ROOT, "evals").glob("*.toml")) + sorted(
    Path(PROJECT_ROOT, "examples/client_template/evals").glob("*.toml")
)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace retrieval and the answer model; record each retrieval."""
    seen: list[dict] = []

    def retrieve(question, k, version, filters):
        seen.append({"question": question, "k": k})
        return PASSAGES

    monkeypatch.setattr(generation, "retrieve_documents", retrieve)
    monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: "Twelve hours.")
    return seen


def test_defaults():
    settings = get_settings()
    assert (settings.max_question_chars, settings.max_answer_k, settings.max_request_bytes) == (1000, 10, 65536)


def test_default_k_above_the_limit_is_a_configuration_error(configure):
    with pytest.raises(LocalRagError, match="RAG_ANSWER_K"):
        configure(answer_k=5, max_answer_k=4)


@pytest.mark.parametrize("limit", ["max_question_chars", "max_answer_k", "max_request_bytes"])
def test_limits_must_be_positive(configure, limit):
    with pytest.raises(LocalRagError, match=f"RAG_{limit.upper()}"):
        configure(**{limit: 0})


def test_question_at_the_limit_is_answered(configure, calls):
    configure(max_question_chars=20)
    assert answer_with_citations("q" * 20, k=1).text == "Twelve hours."
    assert len(calls) == 1


@pytest.mark.parametrize("length", [21, 100_000])
def test_question_over_the_limit_is_refused_before_retrieval(configure, calls, length):
    configure(max_question_chars=20)
    with pytest.raises(LocalRagError, match=f"{length:,} characters; the limit is 20"):
        answer_with_citations("q" * length, k=1)
    assert calls == []


def test_k_at_the_limit_is_answered(configure, calls):
    configure(max_answer_k=4)
    answer_with_citations("How long?", k=4)
    assert calls[0]["k"] == 4


@pytest.mark.parametrize("k", [5, 10_000])
def test_k_over_the_limit_is_refused_before_retrieval(configure, calls, k):
    configure(max_answer_k=4)
    with pytest.raises(LocalRagError, match=f"k is {k}; at most 4"):
        answer_with_citations("How long?", k=k)
    assert calls == []


def test_cli_ask_reports_the_limit(configure, calls, monkeypatch: pytest.MonkeyPatch):
    configure(max_question_chars=20)
    monkeypatch.setattr(sys, "argv", ["local-rag", "ask", "q" * 21])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert "RAG_MAX_QUESTION_CHARS" in str(exit_info.value.code)
    assert calls == []


@pytest.mark.parametrize("path", EVAL_SETS, ids=lambda path: path.name)
def test_saved_questions_fit_the_default_limits(path):
    """A new eval question longer than the default limit would fail every run of its set."""
    settings = get_settings()
    for question in load_eval_set(path).questions:
        assert len(question.question) <= settings.max_question_chars, question.id
        assert max(question.k or (settings.answer_k,)) <= settings.max_answer_k, question.id


class TestApi:
    @pytest.fixture
    def client(self):
        pytest.importorskip("fastapi", reason="needs the api extra: uv sync --extra api")
        from fastapi.testclient import TestClient

        from local_rag.api import create_app

        return lambda: TestClient(create_app())

    def test_question_and_k_over_the_limit_are_422(self, client, configure, calls):
        configure(max_question_chars=20, max_answer_k=4)
        api = client()
        assert api.post("/ask", json={"question": "q" * 20, "k": 4}).status_code == 200
        long = api.post("/ask", json={"question": "q" * 21})
        assert long.status_code == 422
        assert "RAG_MAX_QUESTION_CHARS" in long.json()["detail"]
        many = api.post("/ask", json={"question": "How long?", "k": 5})
        assert many.status_code == 422
        assert "RAG_MAX_ANSWER_K" in many.json()["detail"]
        assert len(calls) == 1

    def test_body_over_the_limit_is_413_before_parsing(self, client, configure, calls):
        configure(max_request_bytes=1024)
        api = client()
        filler = {"question": "How long?", "filters": {"source": ["x" * 2000]}}
        response = api.post("/ask", json=filler)
        assert response.status_code == 413
        assert "1,024 bytes (RAG_MAX_REQUEST_BYTES)" in response.json()["detail"]
        assert calls == []

    def test_chunked_body_without_length_is_counted(self, client, configure, calls):
        configure(max_request_bytes=1024)
        api = client()

        def chunks():
            yield b'{"question": "How long?", "filters": {"source": ["'
            for _ in range(10):
                yield b"x" * 200
            yield b'"]}}'

        response = api.post("/ask", content=chunks(), headers={"content-type": "application/json"})
        assert response.status_code == 413
        assert calls == []

    def test_body_at_the_limit_is_served(self, client, configure, calls):
        configure(max_request_bytes=1024)
        api = client()
        prefix = b'{"question": "How long?", "filters": {"source": ["'
        suffix = b'"]}}'
        body = prefix + b"x" * (1024 - len(prefix) - len(suffix)) + suffix
        assert len(body) == 1024
        response = api.post("/ask", content=body, headers={"content-type": "application/json"})
        assert response.status_code == 200
        assert len(calls) == 1

    def test_get_endpoints_are_not_affected(self, client, configure):
        configure(max_request_bytes=1024)
        api = client()
        assert api.get("/health").status_code == 200
        assert api.get("/indexes").status_code == 200

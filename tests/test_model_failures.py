"""Model failures: timeouts, retries, readiness, and failed answers in the query log. Offline."""

import json
import sys
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from local_rag import LocalRagError, cli, generation, providers, readiness
from local_rag.errors import ModelTimeoutError
from local_rag.providers import ollama
from local_rag.settings import Settings, get_settings


class FlakyChat(BaseChatModel):
    """Raises the queued errors one call at a time, then answers."""

    errors: list[Any] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "flaky"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


class FlakyEmbeddings(Embeddings):
    def __init__(self, errors: list[Exception]) -> None:
        self.errors = errors
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return [0.5]


@pytest.fixture(autouse=True)
def no_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(providers, "RETRY_PAUSE_S", 0)


@pytest.fixture
def chat(monkeypatch: pytest.MonkeyPatch) -> FlakyChat:
    model = FlakyChat()
    monkeypatch.setitem(providers.CHAT_PROVIDERS, "ollama", lambda settings: model)
    return model


def test_defaults():
    settings = get_settings()
    assert (settings.model_timeout, settings.model_retries, settings.ollama_keep_alive) == (120.0, 1, "")
    assert settings.ollama_keep_alive_seconds is None


@pytest.mark.parametrize(("value", "seconds"), [("300", 300), ("45s", 45), ("30m", 1800), ("2h", 7200), ("-1", -1)])
def test_keep_alive_durations(value, seconds):
    assert Settings(ollama_keep_alive=value).ollama_keep_alive_seconds == seconds


@pytest.mark.parametrize("value", ["5 minutes", "1d", "-5", "1.5h"])
def test_keep_alive_rejects_other_text(configure, value):
    with pytest.raises(LocalRagError, match="RAG_OLLAMA_KEEP_ALIVE"):
        configure(ollama_keep_alive=value)


def test_ollama_models_get_the_timeout_and_keep_alive(configure):
    settings = configure(model_timeout=42, ollama_keep_alive="30m")
    for model in (ollama.chat_model(settings), ollama.embeddings(settings)):
        assert model.client_kwargs == {"timeout": 42.0}
        assert model.keep_alive == 1800


def test_a_connection_error_is_retried_once(chat):
    chat.errors = [ConnectionError("refused")]
    assert providers.get_chat_model().invoke("hi").content == "ok"
    assert chat.calls == 2


@pytest.mark.parametrize("retries", [0, 1, 3])
def test_retries_stop_after_the_setting(configure, chat, retries):
    configure(model_retries=retries)
    chat.errors = [ConnectionError("refused")] * (retries + 1)
    with pytest.raises(ConnectionError):
        providers.get_chat_model().invoke("hi")
    assert chat.calls == retries + 1


def test_a_timeout_becomes_a_clear_error_and_is_not_retried(configure, chat):
    configure(model_timeout=7)
    chat.errors = [httpx.ReadTimeout("slow")]
    with pytest.raises(ModelTimeoutError, match="chat model did not answer within 7 s"):
        providers.get_chat_model().invoke("hi")
    assert chat.calls == 1


def test_other_errors_are_not_retried(chat):
    chat.errors = [ValueError("bad request")]
    with pytest.raises(ValueError):
        providers.get_chat_model().invoke("hi")
    assert chat.calls == 1


def test_embeddings_are_guarded_too(monkeypatch: pytest.MonkeyPatch):
    fake = FlakyEmbeddings([ConnectionError("refused")])
    monkeypatch.setitem(providers.EMBEDDING_PROVIDERS, "ollama", lambda settings: fake)
    assert providers.get_embeddings().embed_query("hi") == [0.5]
    fake.errors = [httpx.ConnectTimeout("slow")]
    with pytest.raises(ModelTimeoutError, match="embedding model"):
        providers.get_embeddings().embed_documents(["a"])
    assert fake.calls == 3


def test_installed_models_match_with_or_without_latest(monkeypatch: pytest.MonkeyPatch, configure):
    import ollama as ollama_sdk

    listed = SimpleNamespace(models=[SimpleNamespace(model="nomic-embed-text:latest"), SimpleNamespace(model="x:7b")])
    monkeypatch.setattr(ollama_sdk, "Client", lambda host, timeout: SimpleNamespace(list=lambda: listed))
    assert {"nomic-embed-text", "nomic-embed-text:latest", "x:7b"} <= ollama.installed_models(get_settings())
    configure(chat_model="x:7b")
    assert providers.missing_models() == []
    configure(chat_model="qwen2.5:7b")
    assert providers.missing_models() == ["qwen2.5:7b"]


class TestReadiness:
    @pytest.fixture
    def healthy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(readiness, "missing_models", lambda: [])
        monkeypatch.setattr(readiness, "get_collection_metadata", lambda collection: {"embedding_model": "x"})
        monkeypatch.setattr(readiness, "check_embedding_compatibility", lambda version: None)

    def test_ready_when_every_check_passes(self, healthy):
        result = readiness.check_readiness()
        assert result.ready
        assert [check.name for check in result.checks] == ["model_server", "models", "index"]

    def test_unreachable_server(self, healthy, monkeypatch: pytest.MonkeyPatch):
        def down():
            raise ConnectionError

        monkeypatch.setattr(readiness, "missing_models", down)
        server, models, index = readiness.check_readiness().checks
        assert (server.ok, models.ok, index.ok) == (False, False, True)
        assert "cannot be reached" in server.detail

    def test_server_error_is_reported_not_raised(self, healthy, monkeypatch: pytest.MonkeyPatch):
        def broken():
            raise RuntimeError("internal server error")

        monkeypatch.setattr(readiness, "missing_models", broken)
        server = readiness.check_readiness().checks[0]
        assert not server.ok and "internal server error" in server.detail

    def test_missing_models_are_named(self, healthy, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(readiness, "missing_models", lambda: ["nomic-embed-text"])
        models = readiness.check_readiness().checks[1]
        assert not models.ok and "missing: nomic-embed-text" in models.detail

    def test_index_not_built_names_the_command(self, healthy, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(readiness, "get_collection_metadata", lambda collection: None)
        index = readiness.check_readiness().checks[2]
        assert not index.ok and "index --version v2" in index.detail

    def test_index_built_with_other_embeddings(self, healthy, monkeypatch: pytest.MonkeyPatch):
        def mismatch(version):
            raise LocalRagError("built with embeddings ollama/other")

        monkeypatch.setattr(readiness, "check_embedding_compatibility", mismatch)
        assert "ollama/other" in readiness.check_readiness().checks[2].detail

    def test_unknown_default_index(self, healthy, configure):
        configure(default_collection_version="nope")
        index = readiness.check_readiness().checks[2]
        assert not index.ok and "nope" in index.detail

    def test_cli_check_prints_and_exits_1_when_not_ready(
        self, healthy, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        monkeypatch.setattr(sys, "argv", ["local-rag", "check"])
        cli.main()
        assert "Ready." in capsys.readouterr().out
        monkeypatch.setattr(readiness, "missing_models", lambda: ["qwen2.5:7b"])
        with pytest.raises(SystemExit, match="Not ready"):
            cli.main()
        assert "FAIL  models" in capsys.readouterr().out


class TestApi:
    @pytest.fixture
    def client(self):
        pytest.importorskip("fastapi", reason="needs the api extra: uv sync --extra api")
        from fastapi.testclient import TestClient

        from local_rag.api import create_app

        return TestClient(create_app())

    def _log(self) -> list[dict]:
        path = get_settings().query_log_file
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_ready_is_200_or_503_with_the_checks(self, client, monkeypatch: pytest.MonkeyPatch):
        checks = (readiness.Check("model_server", True, "reachable"), readiness.Check("index", True, "built"))
        monkeypatch.setattr("local_rag.api.check_readiness", lambda: readiness.Readiness(checks))
        assert client.get("/ready").json() == {
            "status": "ready",
            "checks": [
                {"name": "model_server", "ok": True, "detail": "reachable"},
                {"name": "index", "ok": True, "detail": "built"},
            ],
        }
        failed = (readiness.Check("model_server", False, "cannot be reached"),)
        monkeypatch.setattr("local_rag.api.check_readiness", lambda: readiness.Readiness(failed))
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["status"] == "not ready"

    @pytest.mark.parametrize(
        ("error", "status", "kind"),
        [
            (ModelTimeoutError("did not answer within 120 s"), 504, "model_timeout"),
            (ConnectionError("refused"), 503, "model_unreachable"),
            (LocalRagError("No local index found."), 400, "request_error"),
        ],
    )
    def test_failed_answers_get_a_status_and_are_logged(
        self, client, monkeypatch: pytest.MonkeyPatch, error, status, kind
    ):
        def fail(question, k, version, filters):
            raise error

        monkeypatch.setattr(generation, "retrieve_documents", fail)
        response = client.post("/ask", json={"question": "How long?"})
        assert response.status_code == status
        [record] = self._log()
        assert (record["type"], record["error"], record["version"]) == ("query", kind, "v2")
        assert "question" not in record  # metadata mode: no question text

    def test_full_log_keeps_the_question_of_a_failure(self, client, monkeypatch: pytest.MonkeyPatch, configure):
        configure(query_log="full", max_question_chars=5)
        from fastapi.testclient import TestClient

        from local_rag.api import create_app

        response = TestClient(create_app()).post("/ask", json={"question": "How long?"})
        assert response.status_code == 422
        [record] = self._log()
        assert (record["error"], record["question"]) == ("input_limit", "How long?")

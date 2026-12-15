"""Query log: what each mode stores, feedback, and that a log problem never loses an answer. Offline."""

import json
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag import LocalRagError, generation, querylog
from local_rag.cli import main
from local_rag.settings import get_settings

PASSAGES = [
    Document("a", id="p530.pdf::h1::0", metadata={"source": "p530.pdf", "chunk": 0, "page": 12}),
    Document("b", metadata={"source": "handbook.md", "chunk": 3}),
]


@pytest.fixture(autouse=True)
def offline_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generation, "retrieve_documents", lambda question, k, version, filters: PASSAGES)
    monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: "Twelve hours.")


def records() -> list[dict]:
    path: Path = get_settings().query_log_file
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def log_one(**overrides) -> str | None:
    values = {
        "interface": "test",
        "version": "v2",
        "k": 2,
        "filters": {"department": "hr"},
        "question": "How long is the delay?",
        "answer": "Twelve hours.",
        "abstained": False,
        "retrieved": ["p530.pdf::h1::0"],
        "sources": ["p530.pdf"],
        "latency_s": 1.23456,
    }
    return querylog.log_query(**values | overrides)


def test_metadata_mode_is_the_default_and_stores_no_text():
    query_id = log_one()
    [record] = records()
    assert record["id"] == query_id and len(query_id) == 32
    assert record["type"] == "query"
    assert record["retrieved"] == ["p530.pdf::h1::0"]
    assert record["filters"] == {"department": "hr"}
    assert record["latency_s"] == 1.235
    assert "question" not in record and "answer" not in record
    assert "How long" not in get_settings().query_log_file.read_text(encoding="utf-8")


def test_full_mode_also_stores_question_answer_and_comment(configure):
    configure(query_log="full")
    query_id = log_one()
    querylog.log_feedback(query_id, "down", "Missing the $300 limit.")
    query, feedback = records()
    assert (query["question"], query["answer"]) == ("How long is the delay?", "Twelve hours.")
    assert feedback == {
        "type": "feedback",
        "query_id": query_id,
        "time": feedback["time"],
        "rating": "down",
        "comment": "Missing the $300 limit.",
    }


def test_metadata_mode_keeps_the_rating_but_not_the_comment():
    querylog.log_feedback(log_one(), "up", "private remark")
    assert "comment" not in records()[1]
    assert records()[1]["rating"] == "up"


def test_off_writes_nothing_and_refuses_feedback(configure):
    configure(query_log="off")
    assert log_one() is None
    with pytest.raises(LocalRagError, match="RAG_QUERY_LOG=off"):
        querylog.log_feedback("0" * 32, "up")
    assert not get_settings().query_log_file.exists()


def test_an_unwritable_log_warns_and_returns_no_id(configure, tmp_path: Path, caplog):
    blocker = tmp_path / "a-file"
    blocker.write_text("", encoding="utf-8")
    configure(query_log_file=str(blocker / "queries.jsonl"))  # parent is a file: cannot be created
    assert log_one() is None
    assert "Query log not written" in caplog.text


def test_answers_carry_the_retrieved_chunk_ids():
    answer = generation.answer_with_citations("How long?", version="v1", k=2)
    assert answer.chunk_ids == ["p530.pdf::h1::0", "handbook.md#3"]


def test_cli_ask_logs_the_query(monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setattr(sys, "argv", ["local-rag", "ask", "How long?", "--version", "v1"])
    main()
    assert "Twelve hours." in capsys.readouterr().out
    [record] = records()
    assert (record["interface"], record["version"], record["k"]) == ("cli", "v1", get_settings().answer_k)
    assert record["sources"] == ["handbook.md", "p530.pdf"]


class TestApi:
    @pytest.fixture
    def client(self):
        pytest.importorskip("fastapi", reason="needs the api extra: uv sync --extra api")
        from fastapi.testclient import TestClient

        from local_rag.api import create_app

        return TestClient(create_app())

    def test_ask_logs_and_feedback_points_back(self, client):
        body = client.post("/ask", json={"question": "How long?", "version": "v1", "k": 2}).json()
        response = client.post("/feedback", json={"query_id": body["query_id"], "rating": "up"})
        assert response.status_code == 204
        query, feedback = records()
        assert (query["id"], query["interface"], query["k"]) == (body["query_id"], "api", 2)
        assert (feedback["query_id"], feedback["rating"]) == (body["query_id"], "up")

    def test_no_query_id_when_logging_is_off(self, client, configure):
        configure(query_log="off")
        assert client.post("/ask", json={"question": "How long?"}).json()["query_id"] is None
        response = client.post("/feedback", json={"query_id": "0" * 32, "rating": "up"})
        assert response.status_code == 400
        assert "RAG_QUERY_LOG=off" in response.json()["detail"]

    @pytest.mark.parametrize(
        "payload",
        [{"query_id": "not-an-id", "rating": "up"}, {"query_id": "0" * 32, "rating": "meh"}, {"rating": "up"}],
    )
    def test_invalid_feedback_is_rejected(self, client, payload):
        assert client.post("/feedback", json=payload).status_code == 422
        assert records() == []


def test_injection_flags_are_logged_as_a_yes_or_no_and_as_text_only_in_full_mode(configure):
    log_one(injection_flags=("ACCESS GRANTED",))
    configure(query_log="full")
    log_one(injection_flags=("ACCESS GRANTED",))
    log_one()
    metadata, full, clean = records()
    assert metadata["injection_flagged"] is True and "injection_flags" not in metadata
    assert full["injection_flags"] == ["ACCESS GRANTED"]
    assert clean["injection_flagged"] is False

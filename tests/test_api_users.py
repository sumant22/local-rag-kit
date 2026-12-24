"""Personal API keys: the users file, the keys command, and who is calling. Offline."""

import json
import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag import LocalRagError, cli, generation
from local_rag.access import (
    ApiUser,
    Credentials,
    add_user,
    hash_key,
    load_api_keys,
    load_roles,
    load_users,
    revoke_user,
    save_users,
)
from local_rag.settings import PROJECT_ROOT, get_settings

ROLES = """
[roles.hr]
filters = { department = ["hr"] }

[roles.admin]
all_documents = true
"""
SHARED_KEY = "shared-hr-key-0123456789"


@pytest.fixture(autouse=True)
def roles_and_users(tmp_path: Path, configure) -> Path:
    """An access file with roles hr and admin, and an empty users file location."""
    access = tmp_path / "access.toml"
    access.write_text(ROLES, encoding="utf-8")
    users = tmp_path / "secrets" / "api_users.toml"
    configure(access_file=str(access), api_users_file=str(users))
    return users


def credentials(shared: str = "") -> Credentials:
    roles = load_roles()
    if shared:
        get_settings.cache_clear()
    return Credentials(roles, load_api_keys(roles) if shared else {}, get_settings().api_users_file)


# --- users file and keys management ---


def test_added_key_is_returned_once_and_only_its_hash_is_stored(roles_and_users: Path):
    key = add_user("anita", "hr")
    text = roles_and_users.read_text(encoding="utf-8")
    assert key not in text
    assert hash_key(key) in text
    assert load_users()["anita"] == ApiUser("anita", "hr", hash_key(key), load_users()["anita"].created)
    assert len(key) >= 40


def test_each_user_gets_a_different_key():
    assert add_user("anita", "hr") != add_user("bob", "hr")


@pytest.mark.parametrize(
    ("name", "role", "message"),
    [("anita", "nope", "Unknown role 'nope'"), ("has space", "hr", "letters, digits"), ("", "hr", "letters")],
)
def test_bad_new_users_are_refused(name, role, message):
    with pytest.raises(LocalRagError, match=message):
        add_user(name, role)


def test_a_user_cannot_be_added_twice():
    add_user("anita", "hr")
    with pytest.raises(LocalRagError, match="already exists"):
        add_user("anita", "admin")


def test_revoke_removes_only_that_user():
    add_user("anita", "hr")
    add_user("bob", "hr")
    revoke_user("anita")
    assert list(load_users()) == ["bob"]
    with pytest.raises(LocalRagError, match="No user 'anita'"):
        revoke_user("anita")


def test_missing_users_file_means_no_users():
    assert load_users() == {}


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        ('[users."a b"]\nrole = "hr"\nkey_sha256 = "' + "0" * 64 + '"', "names may use"),
        ('[users.anita]\nkey_sha256 = "' + "0" * 64 + '"', "needs role"),
        ('[users.anita]\nrole = "hr"\nkey_sha256 = "not-a-hash"', "64 lowercase hex"),
        (
            '[users.a]\nrole = "hr"\nkey_sha256 = "'
            + "0" * 64
            + '"\n[users.b]\nrole = "hr"\nkey_sha256 = "'
            + "0" * 64
            + '"',
            "same key",
        ),
        ("[users", "Could not parse"),
    ],
)
def test_invalid_users_files_are_refused(roles_and_users: Path, toml: str, message: str):
    roles_and_users.parent.mkdir(parents=True)
    roles_and_users.write_text(toml, encoding="utf-8")
    with pytest.raises(LocalRagError, match=message):
        load_users()


def test_saving_leaves_no_temporary_file(roles_and_users: Path):
    save_users({"anita": ApiUser("anita", "hr", "0" * 64, "2026-12-24")})
    assert [path.name for path in roles_and_users.parent.iterdir()] == ["api_users.toml"]


# --- who is calling ---


def test_personal_and_shared_keys_name_the_caller(configure):
    key = add_user("anita", "hr")
    configure(api_keys=f"admin:{SHARED_KEY}")
    found = credentials(shared="yes")
    personal = found.caller(key)
    assert (personal.user, personal.role.name) == ("anita", "hr")
    shared = found.caller(SHARED_KEY)
    assert (shared.user, shared.role.name) == (None, "admin")
    assert found.caller("wrong-key-0123456789abcdef") is None
    assert found.caller(None) is None
    assert not found.is_open


def test_no_keys_of_either_kind_means_open():
    assert credentials().is_open


def test_added_and_revoked_users_apply_without_a_restart():
    found = credentials()
    assert found.is_open
    key = add_user("anita", "hr")
    assert found.caller(key).user == "anita"
    assert not found.is_open
    other = add_user("bob", "hr")
    revoke_user("anita")
    assert found.caller(key) is None
    assert found.caller(other).user == "bob"


def test_a_broken_users_file_accepts_no_personal_key_and_stays_closed(roles_and_users: Path, configure):
    key = add_user("anita", "hr")
    configure(api_keys=f"admin:{SHARED_KEY}")
    found = credentials(shared="yes")
    roles_and_users.write_text("[users", encoding="utf-8")
    assert found.caller(key) is None
    assert found.caller(SHARED_KEY).role.name == "admin"
    assert not found.is_open
    roles_and_users.write_text("", encoding="utf-8")
    save_users({"anita": ApiUser("anita", "hr", hash_key(key), "2026-12-24")})
    assert found.caller(key).user == "anita"


def test_broken_file_without_shared_keys_does_not_open_the_api(roles_and_users: Path):
    add_user("anita", "hr")
    found = credentials()
    roles_and_users.write_text("[users", encoding="utf-8")
    assert not found.is_open


def test_unknown_role_in_the_users_file_stops_start_up():
    save_users({"anita": ApiUser("anita", "gone", "0" * 64, "2026-12-24")})
    with pytest.raises(LocalRagError, match="unknown role 'gone'"):
        credentials()


# --- the keys command ---


def run_cli(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["local-rag", *args])
    cli.main()


def test_keys_command_adds_lists_and_revokes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    run_cli(monkeypatch, "keys", "add", "anita", "--role", "hr")
    added = capsys.readouterr().out
    key = added.split("shown only now:")[1].split()[0]
    assert load_users()["anita"].key_sha256 == hash_key(key)
    run_cli(monkeypatch, "keys", "list")
    listed = capsys.readouterr().out
    assert "anita" in listed and "role hr" in listed
    assert key not in listed and hash_key(key) not in listed
    run_cli(monkeypatch, "keys", "revoke", "anita")
    assert "Revoked 'anita'" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="No user 'anita'"):
        run_cli(monkeypatch, "keys", "revoke", "anita")


def test_the_users_file_is_git_ignored():
    ignored = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/api_users.toml" in ignored
    assert get_settings.__wrapped__().api_users_file.name == "api_users.toml"


# --- the API ---


class TestApi:
    @pytest.fixture
    def answers(self, monkeypatch: pytest.MonkeyPatch) -> list:
        seen = []

        def retrieve(question, k, version, filters):
            seen.append(filters)
            return [Document("a", metadata={"source": "hr.md", "chunk": 0, "department": "hr"})]

        monkeypatch.setattr(generation, "retrieve_documents", retrieve)
        monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: "An answer.")
        return seen

    @pytest.fixture
    def client(self):
        pytest.importorskip("fastapi", reason="needs the api extra: uv sync --extra api")
        from fastapi.testclient import TestClient

        from local_rag.api import create_app

        return lambda: TestClient(create_app())

    def _log(self) -> list[dict]:
        path = get_settings().query_log_file
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_a_personal_key_answers_with_its_role_and_logs_the_user(self, client, answers):
        key = add_user("anita", "hr")
        api = client()
        assert api.post("/ask", json={"question": "Leave?"}).status_code == 401
        response = api.post("/ask", json={"question": "Leave?"}, headers={"X-API-Key": key})
        assert response.status_code == 200
        assert answers == [{"department": ["hr"]}]
        query_id = response.json()["query_id"]
        assert (
            api.post("/feedback", json={"query_id": query_id, "rating": "up"}, headers={"X-API-Key": key}).status_code
            == 204
        )
        query, feedback = self._log()
        assert (query["user"], query["role"], feedback["user"]) == ("anita", "hr", "anita")
        raw = get_settings().query_log_file.read_text(encoding="utf-8")
        assert key not in raw and hash_key(key) not in raw

    def test_an_open_api_closes_when_the_first_user_is_added(self, client, answers):
        api = client()
        assert api.post("/ask", json={"question": "Leave?"}).status_code == 200
        key = add_user("anita", "hr")
        assert api.post("/ask", json={"question": "Leave?"}).status_code == 401
        assert api.post("/ask", json={"question": "Leave?"}, headers={"X-API-Key": key}).status_code == 200
        revoke_user("anita")
        add_user("bob", "admin")
        assert api.post("/ask", json={"question": "Leave?"}, headers={"X-API-Key": key}).status_code == 401

    def test_shared_role_keys_log_no_user(self, client, answers, configure):
        configure(api_keys=f"hr:{SHARED_KEY}")
        response = client().post("/ask", json={"question": "Leave?"}, headers={"X-API-Key": SHARED_KEY})
        assert response.status_code == 200
        [query] = self._log()
        assert query["role"] == "hr" and "user" not in query

    def test_an_invalid_users_file_stops_the_server(self, client, roles_and_users: Path):
        roles_and_users.parent.mkdir(parents=True)
        roles_and_users.write_text("[users", encoding="utf-8")
        with pytest.raises(LocalRagError, match="Could not parse users file"):
            client()

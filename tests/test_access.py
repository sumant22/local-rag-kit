"""Access control level 1: roles, API keys, and that a key never retrieves chunks outside its role. Offline."""

import json
from pathlib import Path

import pytest

from local_rag import LocalRagError, generation
from local_rag.access import Role, load_api_keys, load_roles, restrict_filters, role_for_key
from local_rag.errors import AccessDeniedError
from local_rag.ingestion import index_documents
from local_rag.providers.chroma import build_filter
from local_rag.retrieval import parse_filters, retrieve_documents
from local_rag.retrieval.keyword import matches
from local_rag.settings import get_settings

HR_KEY = "hr-key-0123456789abcdef"
SALES_KEY = "sales-key-0123456789abcdef"
ADMIN_KEY = "admin-key-0123456789abcdef"
ROLES = """
[roles.hr]
filters = { department = ["hr", "all"] }

[roles.sales]
filters = { department = "sales" }

[roles.admin]
all_documents = true
"""
DOCUMENTS = {
    "hr.md": ("hr", "# Leave\n\nEmployees get 25 days of paid leave per year.\n"),
    "sales.md": ("sales", "# Targets\n\nThe sales leave target bonus is 4 percent per quarter.\n"),
    "all.md": ("all", "# Office\n\nThe office leave policy applies to everyone; it opens at 8 am.\n"),
    "unlabelled.md": (None, "# Secret\n\nUnlabelled leave notes that no role was granted.\n"),
}


@pytest.fixture
def roles_file(tmp_path: Path, configure) -> Path:
    path = tmp_path / "access.toml"
    path.write_text(ROLES, encoding="utf-8")
    configure(access_file=str(path))
    return path


@pytest.fixture
def labelled_index(documents_dir: Path, fake_embeddings) -> None:
    """v2 index of four documents: three with a department, one without."""
    metadata = []
    for name, (department, text) in DOCUMENTS.items():
        (documents_dir / name).write_text(text, encoding="utf-8")
        if department:
            metadata.append(f'[files."{name}"]\ndepartment = "{department}"\n')
    (documents_dir / "_metadata.toml").write_text("".join(metadata), encoding="utf-8")
    index_documents("v2")


# --- roles file ---


def test_the_kit_access_file_is_valid():
    roles = load_roles()
    assert roles["admin"].all_documents
    assert roles["travel"].filters == {"source": ["travel_handbook.md"]}


def test_roles_normalize_single_values_to_lists(roles_file: Path):
    roles = load_roles()
    assert roles["hr"] == Role("hr", {"department": ["hr", "all"]})
    assert roles["sales"].filters == {"department": ["sales"]}


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        ("[roles.x]\ndescription = 'nothing'\n", "grants nothing"),
        ("[roles.x]\nfilters = {}\n", "grants nothing"),
        ("[roles.x]\nall_documents = true\nfilters = { a = 'b' }\n", "not both"),
        ("[roles.x]\nfilter = { a = 'b' }\n", "unknown keys filter"),
        ("[roles.x]\nfilters = { a = [] }\n", "one or more"),
        ("[roles.x]\nfilters = { a = [{ b = 1 }] }\n", "one or more"),
        ("title = 'no roles'\n", "defines no roles"),
    ],
)
def test_invalid_roles_are_refused(tmp_path: Path, toml: str, message: str):
    path = tmp_path / "access.toml"
    path.write_text(toml, encoding="utf-8")
    with pytest.raises(LocalRagError, match=message):
        load_roles(path)


def test_missing_access_file(tmp_path: Path):
    with pytest.raises(LocalRagError, match="Access file not found"):
        load_roles(tmp_path / "none.toml")


# --- keys ---


def test_keys_map_to_roles(roles_file: Path, configure):
    configure(api_keys=f"hr:{HR_KEY}, admin:{ADMIN_KEY}")
    keys = load_api_keys(load_roles())
    assert role_for_key(HR_KEY, keys).name == "hr"
    assert role_for_key(ADMIN_KEY, keys).name == "admin"
    assert role_for_key("wrong-key-0123456789abcdef", keys) is None
    assert role_for_key(None, keys) is None


def test_no_keys_means_none(roles_file: Path):
    assert load_api_keys(load_roles()) == {}


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (HR_KEY, "must look like role:key"),
        (f"boss:{HR_KEY}", "unknown role 'boss'"),
        ("hr:short", "at least 20 characters"),
        (f"hr:{HR_KEY},sales:{HR_KEY}", "repeats an earlier key"),
    ],
)
def test_bad_keys_are_refused_without_showing_them(roles_file: Path, configure, value: str, message: str):
    configure(api_keys=value)
    with pytest.raises(LocalRagError, match=message) as raised:
        load_api_keys(load_roles())
    assert HR_KEY not in str(raised.value)


# --- filters ---


def test_role_filters_are_added_and_can_only_be_narrowed():
    hr = Role("hr", {"department": ["hr", "all"]})
    assert restrict_filters(None, hr) == {"department": ["hr", "all"]}
    assert restrict_filters({"page": 2}, hr) == {"page": 2, "department": ["hr", "all"]}
    assert restrict_filters({"department": "hr"}, hr) == {"department": ["hr"]}
    assert restrict_filters({"department": ["sales", "all"]}, hr) == {"department": ["all"]}
    with pytest.raises(AccessDeniedError, match="does not allow"):
        restrict_filters({"department": "sales"}, hr)


def test_list_filters_mean_any_of_the_values():
    assert build_filter({"department": ["hr", "all"]}) == {"department": {"$in": ["hr", "all"]}}
    assert build_filter({"department": ["hr"], "page": 2}) == {"$and": [{"department": {"$in": ["hr"]}}, {"page": 2}]}
    assert matches({"department": "all"}, {"department": ["hr", "all"]})
    assert not matches({"department": "sales"}, {"department": ["hr", "all"]})
    assert not matches({}, {"department": ["hr", "all"]})


def test_repeated_cli_filter_keys_become_a_list():
    assert parse_filters(["page=2", "page=3", "source=a.md"]) == {"page": [2, 3], "source": "a.md"}


@pytest.mark.parametrize("method", ["vector", "keyword", "hybrid"])
def test_role_filters_hide_other_and_unlabelled_chunks(labelled_index, configure, method: str):
    configure(retrieval_method=method)
    hr = Role("hr", {"department": ["hr", "all"]})
    found = retrieve_documents("leave", k=20, version="v2", filters=restrict_filters(None, hr))
    assert {document.metadata["source"] for document in found} == {"hr.md", "all.md"}


# --- API ---


@pytest.fixture
def api(roles_file: Path, configure):
    pytest.importorskip("fastapi", reason="needs the api extra: uv sync --extra api")
    from fastapi.testclient import TestClient

    from local_rag.api import create_app

    def make(keys: str = f"hr:{HR_KEY},sales:{SALES_KEY},admin:{ADMIN_KEY}") -> TestClient:
        configure(api_keys=keys)
        return TestClient(create_app())

    return make


@pytest.fixture
def seen_filters(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace the answer model; record the filters retrieval receives."""
    seen = []
    original = generation.retrieve_documents

    def retrieve(question, k, version, filters):
        seen.append(filters)
        return original(question, k=k, version=version, filters=filters)

    monkeypatch.setattr(generation, "retrieve_documents", retrieve)
    monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: "An answer.")
    return seen


def ask(client, key: str | None, **body):
    headers = {"X-API-Key": key} if key else {}
    return client.post("/ask", json={"question": "leave", "version": "v2", "k": 4} | body, headers=headers)


def test_without_keys_the_api_is_open_and_warns(api, labelled_index, seen_filters, caplog):
    client = api("")
    assert "No API keys set" in caplog.text
    assert ask(client, None).status_code == 200
    assert seen_filters == [None]


def test_with_keys_every_data_endpoint_needs_one(api):
    client = api()
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    for response in (
        client.get("/indexes"),
        ask(client, None),
        ask(client, "wrong-key-0123456789abcdef"),
        client.post("/feedback", json={"query_id": "0" * 32, "rating": "up"}),
    ):
        assert response.status_code == 401
        assert "API key" in response.json()["detail"]
    assert client.get("/indexes", headers={"X-API-Key": HR_KEY}).status_code == 200


def test_a_key_only_retrieves_its_role(api, labelled_index, seen_filters):
    client = api()
    for key, expected in ((HR_KEY, {"hr.md", "all.md"}), (SALES_KEY, {"sales.md"})):
        response = ask(client, key)
        assert response.status_code == 200
        assert {citation["source"] for citation in response.json()["citations"]} == expected
    everything = ask(client, ADMIN_KEY).json()["citations"]
    assert {citation["source"] for citation in everything} == set(DOCUMENTS)
    assert seen_filters[-1] is None  # all_documents: no filter added


def test_request_filters_cannot_widen_a_role(api, labelled_index, seen_filters):
    client = api()
    response = ask(client, HR_KEY, filters={"department": "sales"})
    assert response.status_code == 403
    assert "does not allow" in response.json()["detail"]
    # A filter on another key is combined with the role's, not used instead of it.
    response = ask(client, HR_KEY, filters={"source": ["sales.md", "hr.md"]})
    assert {citation["source"] for citation in response.json()["citations"]} == {"hr.md"}
    assert seen_filters[-1] == {"source": ["sales.md", "hr.md"], "department": ["hr", "all"]}


def test_empty_filter_lists_are_rejected(api):
    assert ask(api(""), None, filters={"department": []}).status_code == 422


def test_the_query_log_records_the_role_not_the_key(api, labelled_index, seen_filters):
    ask(api(), HR_KEY)
    text = get_settings().query_log_file.read_text(encoding="utf-8")
    assert json.loads(text)["role"] == "hr"
    assert HR_KEY not in text


def test_a_bad_key_configuration_stops_the_server(api):
    with pytest.raises(LocalRagError, match="unknown role"):
        api(f"boss:{HR_KEY}")

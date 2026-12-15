from pathlib import Path

import pytest

from local_rag import settings
from local_rag.errors import LocalRagError


def test_defaults(configure):
    current = configure()
    assert current.chat_model == "qwen2.5:7b"
    assert current.embedding_model == "nomic-embed-text"
    assert (current.chunk_size, current.chunk_overlap) == (500, 80)
    assert current.answer_k == 1
    assert current.eval_set == settings.PROJECT_ROOT / "evals" / "handbook.toml"


def test_environment_overrides_default(configure):
    current = configure(chat_model="llama3.1:8b", chunk_size=800, answer_k=3)
    assert current.chat_model == "llama3.1:8b"
    assert current.chunk_size == 800
    assert current.answer_k == 3


def test_relative_paths_resolve_against_project_root(configure):
    current = configure(documents_dir="some/folder")
    assert current.documents_dir == settings.PROJECT_ROOT / "some" / "folder"


def test_overlap_must_be_smaller_than_size(configure):
    with pytest.raises(LocalRagError, match="RAG_CHUNK_OVERLAP"):
        configure(chunk_size=100, chunk_overlap=100)


def test_invalid_value_names_the_variable(configure):
    with pytest.raises(LocalRagError, match="RAG_ANSWER_K"):
        configure(answer_k=0)


def test_unknown_provider_is_rejected(configure):
    with pytest.raises(LocalRagError, match="RAG_LLM_PROVIDER"):
        configure(llm_provider="nope")


def test_blank_ollama_url_means_default(configure):
    assert configure(ollama_base_url="  ").ollama_base_url is None


def test_env_file_is_read_and_unknown_keys_rejected(monkeypatch, tmp_path: Path):
    env_file = tmp_path / ".env"
    monkeypatch.setattr(settings, "ENV_FILE", env_file)
    monkeypatch.setitem(settings.Settings.model_config, "env_file", env_file)

    env_file.write_text("RAG_CHAT_MODEL=from-env-file\nOTHER_TOOL=ignored\n", encoding="utf-8")
    settings.get_settings.cache_clear()
    assert settings.get_settings().chat_model == "from-env-file"

    env_file.write_text("RAG_CHAT_MODLE=typo\n", encoding="utf-8")
    settings.get_settings.cache_clear()
    with pytest.raises(LocalRagError, match="RAG_CHAT_MODLE"):
        settings.get_settings()


def test_project_root_is_the_kit_checkout_or_the_client_folder(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.delenv("RAG_PROJECT_ROOT", raising=False)
    assert settings.find_project_root() == settings.KIT_ROOT  # running from this source checkout
    # Installed as a dependency (no kit checkout around the package): the client's folder.
    monkeypatch.setattr(settings, "KIT_ROOT", tmp_path / "site-packages")
    monkeypatch.chdir(tmp_path)
    assert settings.find_project_root() == Path.cwd()
    monkeypatch.setenv("RAG_PROJECT_ROOT", str(tmp_path / "client"))
    assert settings.find_project_root() == (tmp_path / "client").resolve()

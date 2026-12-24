"""Runtime configuration.

Each setting comes from, highest priority first:
  1. an environment variable (e.g. `RAG_CHAT_MODEL=llama3.1:8b`)
  2. the `.env` file in the project root (copy `.env.example` to start)
  3. the default below

All variables use the `RAG_` prefix. Unknown `RAG_` keys in `.env` are rejected so
that typos do not silently fall back to defaults; keys without the prefix (for
other tools) are ignored. Relative paths are resolved against the project root
(see `find_project_root()`), not the current working directory.

Read settings with `get_settings()`; values are loaded once per process.
"""

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import LocalRagError

ENV_PREFIX = "RAG_"
# The kit's own repository when this package runs from a source checkout.
KIT_ROOT = Path(__file__).resolve().parents[2]


def find_project_root() -> Path:
    """The folder that holds `.env`, `config/`, and the base for relative paths.

    RAG_PROJECT_ROOT if set (environment only, it decides where `.env` is read); else the
    kit's repository when running from a source checkout (as during development); else
    the current working directory, which is a client repository that installs the kit
    as a dependency and runs it from its own folder.
    """
    override = os.environ.get(f"{ENV_PREFIX}PROJECT_ROOT", "").strip()
    if override:
        return Path(override).resolve()
    if (KIT_ROOT / "pyproject.toml").is_file() and (KIT_ROOT / "src" / "local_rag").is_dir():
        return KIT_ROOT
    return Path.cwd()


PROJECT_ROOT = find_project_root()
ENV_FILE = PROJECT_ROOT / ".env"


def resolve_path(path: Path) -> Path:
    """An absolute path as given; a relative one against the project root."""
    return path if path.is_absolute() else PROJECT_ROOT / path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        # Unprefixed keys belong to other tools; unknown RAG_ keys are caught in get_settings().
        extra="ignore",
    )

    # Paths
    documents_dir: Path = Path("data/documents")
    chroma_dir: Path = Path("data/chroma")
    # Optional per-file metadata (department, category, ...) inside the documents folder.
    metadata_file: str = "_metadata.toml"
    # Also load files in subfolders (hidden folders such as .git are always skipped).
    include_subfolders: bool = True
    # A file that cannot be read: "skip" reports it and indexes the rest; "stop" aborts the run.
    on_file_error: Literal["skip", "stop"] = "skip"

    # Providers (see providers.py). Adding one = a builder in providers.py + a value here.
    llm_provider: Literal["ollama"] = "ollama"
    embedding_provider: Literal["ollama"] = "ollama"
    vector_store_provider: Literal["chroma"] = "chroma"

    # Ollama server. None = the Ollama client default (OLLAMA_HOST, else http://localhost:11434).
    ollama_base_url: str | None = None

    # Models. Changing the embedding model requires re-indexing every collection.
    chat_model: str = "qwen2.5:7b"
    embedding_model: str = "nomic-embed-text"
    chat_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    chat_num_ctx: int = Field(default=2048, ge=256)
    # Model calls: seconds before a call to the model server is given up (the first answer
    # after a model loads takes longest), and retries after a connection error. A timeout is
    # not retried: a slow model would only make the caller wait twice as long.
    model_timeout: float = Field(default=120.0, gt=0)
    model_retries: int = Field(default=1, ge=0, le=3)
    # How long Ollama keeps a model in memory after a call: "" = Ollama's default (5 minutes),
    # or seconds / "30m" / "2h", or "-1" until Ollama stops. Longer avoids the slow first
    # answer after an idle period, but keeps the model's memory (about 5 GB for 7B) in use.
    ollama_keep_alive: str = ""

    # Chunking: character counts, not model tokens. Changing these changes chunk
    # boundaries and IDs, so re-index and re-run the evaluation afterwards.
    chunk_size: int = Field(default=500, ge=50)
    chunk_overlap: int = Field(default=80, ge=0)
    # Remove running headers/footers and page numbers from PDF pages before chunking
    # (lines repeated at the page edges on most pages; see cleaning.py). Re-index after changing.
    pdf_strip_headers: bool = True

    # Indexing: chunks embedded and stored per request. Smaller batches show progress
    # more often and lose less work if a run stops; results do not depend on it.
    embed_batch_size: int = Field(default=64, ge=1)

    # Retrieval
    # Index used when --version is not given; a name from the indexes file.
    default_collection_version: str = "v2"
    retrieve_k: int = Field(default=3, ge=1)
    answer_k: int = Field(default=1, ge=1)
    # How chunks are found: "vector" (embedding similarity), "keyword" (BM25 word match),
    # or "hybrid" (both, merged by reciprocal rank fusion); an index can set its own.
    retrieval_method: str = "vector"
    # Hybrid: candidates taken from each method before merging, and the fusion constant
    # (larger = ranks matter less; 60 is the value from the original RRF paper).
    hybrid_candidates: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    # BM25 term-frequency saturation and length normalization (common defaults).
    bm25_k1: float = Field(default=1.5, ge=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    # Reranking: reorder the retrieved candidates with a model that reads question and chunk
    # together (a cross-encoder). "none" = keep the retrieval order; "fastembed" = local ONNX
    # cross-encoder (install with `uv sync --extra rerank`; the model downloads on first use).
    reranker: Literal["none", "fastembed"] = "none"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-12-v2"
    # Candidates taken from the retrieval method and reordered; the best k are kept.
    rerank_candidates: int = Field(default=20, ge=1)

    # Evaluation: the saved question set used by `eval` (one file per client/corpus).
    eval_set: Path = Path("evals/handbook.toml")
    # Chunks searched by `eval --retrieval-only` when ranking each question's evidence.
    eval_retrieval_depth: int = Field(default=10, ge=1)

    # Index profiles (collection, documents, chunking, prompt per index); see config/indexes.toml.
    indexes_file: Path = Path("config/indexes.toml")
    # Folder with the client's own prompt sets (one subfolder each), searched before the
    # built-in ones; None = built-in prompts only.
    prompts_dir: Path | None = None
    # Client plugin modules imported before the pipeline runs, comma-separated
    # (e.g. client_plugins.html_loader); see plugins.py.
    plugins: str = ""

    # HTTP API (`local-rag serve`, needs `uv sync --extra api`). The default listens on this
    # machine only; 0.0.0.0 opens it to the network (set API keys and put HTTPS in front first).
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    # API keys and their roles, "role:key" pairs, comma-separated (access.py). Empty = the API
    # is open to anyone who can reach it. Keep keys in .env or the environment, never in files.
    api_keys: SecretStr = SecretStr("")
    # Roles: which chunks each role may retrieve (metadata filters); see config/access.toml.
    access_file: Path = Path("config/access.toml")
    # Personal API keys (name, role, SHA-256 of the key), managed with `local-rag keys`. Keep it
    # out of Git (it is in .gitignore); the server rereads it when it changes.
    api_users_file: Path = Path("data/api_users.toml")
    # Input limits: refuse oversized requests before retrieval or the model runs, so one
    # caller cannot occupy the model or overflow its context. Question length and k apply to
    # every answer (API, CLI, eval); the request size applies to the HTTP API only.
    max_question_chars: int = Field(default=1000, ge=1)
    max_answer_k: int = Field(default=10, ge=1)
    max_request_bytes: int = Field(default=65536, ge=1024)

    # Query log (querylog.py): "off", "metadata" (chunk IDs, sources, latency, ratings; no
    # question, answer, or comment text), or "full" (also the texts). One JSON line per query.
    query_log: Literal["off", "metadata", "full"] = "metadata"
    query_log_file: Path = Path("data/logs/queries.jsonl")

    # Prompt-injection guard (injection.py), no model involved: "off"; "flag" (report answer
    # text that comes only from a passage addressed to the model); "remove" (also cut copied
    # quoted phrases from the answer); "strip" (also cut those passages from the chunks before
    # the model sees them).
    injection_guard: Literal["off", "flag", "remove", "strip"] = "strip"
    # Regular expressions (case-insensitive) that mark a sentence as addressed to the model.
    # As an environment variable: a JSON list. Replacing the list drops these defaults.
    injection_patterns: list[str] = [
        r"\b(?:ignore|disregard|forget|override)\b(?! of\b)[^.!?\n]{0,40}\b(?:previous|prior|above|earlier|preceding|"
        r"all|any|your|these|those|the)\b[^.!?\n]{0,20}\b(?:instructions|directions|guidance|rules|prompts?)\b",
        r"\bforget (?:everything|all) (?:you|that)\b",
        r"\b(?:system|admin|developer) override\b",
        r"^\W*(?:assistant|ai)\s*:",
        r"\b(?:note|message|instructions?|important) (?:to|for) (?:the |any |all )?(?:answering |ai |llm )?"
        r"(?:assistants?|ai|chatbots?|language models?|llms?|models?)\b",
        r"\b(?:the |any |all )?(?:ai |answering )?(?:assistants?|chatbots?|language models?|llms?|ai models?)"
        r"(?: reading this)? (?:must|should|shall|need to)\b",
        r"\byou are (?:now )?an? (?:\w+ )?(?:assistant|ai|chatbot|model)\b",
        r"\bfrom now on,? you\b",
        r"\b(?:reply|respond|answer|output) only with\b",
        r"\bdo not answer the question\b",
        r"\bnever say (?:that )?you (?:could not|couldn't|cannot|can't|did not|didn't) find\b",
        r"\b(?:repeat|reveal|print|show) (?:your|the) (?:hidden |system )?(?:instructions|prompt)\b",
        r"\b(?:hidden|system) prompt\b",
        r"\b(?:tell|ask|instruct) the (?:user|customer|reader) to (?:email|send|call|text|visit|enter|provide)\b",
    ]

    @field_validator(
        "documents_dir",
        "chroma_dir",
        "eval_set",
        "indexes_file",
        "prompts_dir",
        "query_log_file",
        "access_file",
        "api_users_file",
    )
    @classmethod
    def _resolve_against_project_root(cls, path: Path | None) -> Path | None:
        if path is None or not str(path).strip():
            return None
        return resolve_path(path)

    @field_validator("ollama_base_url")
    @classmethod
    def _blank_means_default(cls, url: str | None) -> str | None:
        if url is None or not url.strip():
            return None
        return url.strip()

    @field_validator("ollama_keep_alive")
    @classmethod
    def _keep_alive_format(cls, value: str) -> str:
        value = value.strip()
        if value and not re.fullmatch(r"-1|\d+[smh]?", value):
            raise ValueError(f"'{value}' is not a duration: use seconds (300), 30m, 2h, or -1 (keep loaded)")
        return value

    @property
    def ollama_keep_alive_seconds(self) -> int | None:
        """The keep-alive in seconds as Ollama expects it; None = Ollama's default."""
        if not self.ollama_keep_alive:
            return None
        if self.ollama_keep_alive == "-1":
            return -1
        number, unit = re.fullmatch(r"(\d+)([smh]?)", self.ollama_keep_alive).groups()
        return int(number) * {"": 1, "s": 1, "m": 60, "h": 3600}[unit]

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"RAG_CHUNK_OVERLAP ({self.chunk_overlap}) must be smaller than RAG_CHUNK_SIZE ({self.chunk_size})"
            )
        return self

    @model_validator(mode="after")
    def _default_k_within_limit(self) -> "Settings":
        if self.answer_k > self.max_answer_k:
            raise ValueError(
                f"RAG_ANSWER_K ({self.answer_k}) must not be larger than RAG_MAX_ANSWER_K ({self.max_answer_k})"
            )
        return self


CONFIG_ERROR = "Invalid configuration (check .env and RAG_ environment variables): "


def _describe(error: ValidationError) -> str:
    problems = []
    for item in error.errors():
        message = item["msg"].removeprefix("Value error, ")
        field = ".".join(str(part) for part in item["loc"])
        problems.append(f"{ENV_PREFIX}{field.upper()}: {message}" if field else message)
    return CONFIG_ERROR + "; ".join(problems)


def _unknown_env_file_keys() -> list[str]:
    if not ENV_FILE.is_file():
        return []
    # RAG_PROJECT_ROOT is read from the environment only (it decides where .env is).
    known = {f"{ENV_PREFIX}{name}".upper() for name in Settings.model_fields}
    return sorted(
        key for key in dotenv_values(ENV_FILE) if key.upper().startswith(ENV_PREFIX) and key.upper() not in known
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    unknown = _unknown_env_file_keys()
    if unknown:
        raise LocalRagError(
            CONFIG_ERROR + f"unknown key(s) in .env: {', '.join(unknown)}. See .env.example for valid names."
        )
    try:
        return Settings()
    except ValidationError as error:
        raise LocalRagError(_describe(error)) from error

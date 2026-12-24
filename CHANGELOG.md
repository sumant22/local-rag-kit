# Changelog

All notable changes are recorded here. Format based on [Keep a Changelog](https://keepachangelog.com/); versions follow [Semantic Versioning](https://semver.org/). While the public API (`local_rag`) and the `RAG_` settings stay compatible, new features bump MINOR and fixes bump PATCH.

## [Unreleased]

### Added
- Input limits (#11): questions longer than `RAG_MAX_QUESTION_CHARS` (default 1,000 characters) and `k` above `RAG_MAX_ANSWER_K` (default 10) are refused before retrieval or the model runs, in the API (422), the CLI, and the eval; HTTP request bodies over `RAG_MAX_REQUEST_BYTES` (default 64 KB) get 413 before they are parsed. `RAG_ANSWER_K` larger than `RAG_MAX_ANSWER_K` is a configuration error.
- Model failure handling (#12): `GET /ready` and a `check` command report whether the model server answers, both models are installed, and the default index is built (503 with the failed checks); Docker Compose marks the app healthy only when ready. Model calls time out after `RAG_MODEL_TIMEOUT` seconds (default 120; API 504) and retry connection errors `RAG_MODEL_RETRIES` times (default 1); `RAG_OLLAMA_KEEP_ALIVE` sets how long Ollama keeps a model loaded. Failed questions are recorded in the query log with an `error` kind.

- Personal API keys (#13): `local-rag keys add <name> --role <role>` creates a key per person (shown once; only its SHA-256 hash is stored, in the git-ignored `RAG_API_USERS_FILE`, default `data/api_users.toml`), `keys list` and `keys revoke` manage them, and the running server rereads the file, so revoking needs no restart. The query log and feedback lines name the user (`user`, personal keys only). Shared role keys in `RAG_API_KEYS` keep working unchanged.

### Fixed
- Docker: the image now creates `data/logs` (and the new `data/users`), so the named volumes belong to the app user; before, a fresh `logs` volume could be root-owned and the query log not written.

### Changed
- `get_chat_model()` and `get_embeddings()` return the provider's model wrapped with the timeout and retry rules (`GuardedChatModel`, `GuardedEmbeddings`); code that only calls `invoke`, `embed_query`, or `embed_documents` is unaffected.

## [1.0.0] - 2026-12-16

First release in this repository. Development up to here (v0.1.0 to v0.10.0) happened in a private repository; this release contains its final state without the history.

### Added
- One pipeline for local documents: Markdown, text-based PDF, and Word (`.docx`) loading, also in subfolders; PDF running header and footer removal; three chunking strategies (`fixed`, `markdown_headings`, `sections`); embeddings and answers through Ollama; Chroma as the vector store.
- Incremental indexing by content hash, batched embedding with progress, per-file errors that do not stop a run, and optional per-file metadata (`_metadata.toml`) with `--filter` search.
- Index profiles in `config/indexes.toml`, prompt sets as folders of text files, and every tunable as a `RAG_` setting (`.env.example`); `config show` prints what is active.
- Retrieval methods `vector` (default), `keyword` (BM25), and `hybrid`, plus an optional local reranker (extra `rerank`).
- Answers with numbered citations (source, page, section) and a fixed refusal message when the documents do not contain the answer.
- Evaluation: question sets with required facts and unsupported questions, a retrieval-only mode, and a baseline gate (`eval --baseline`) that fails on regressions and on any change to prompt, models, or questions. Sets for the sample handbook, prompt injection, and an IRS publications pilot.
- Extension without forking: `register_loader`, `register_chunker`, and `register_retriever`; client plugins (`RAG_PLUGINS`); contract checks (`check_loader`, `check_chunker`); a client repository template in `examples/client_template`.
- HTTP API (extra `api`): `/health`, `/indexes`, `/ask`, `/feedback`, and a demo page; API keys mapped to roles whose metadata filters limit what each key can search (`config/access.toml`).
- Query log (JSON lines; metadata only by default) with feedback ratings.
- Prompt-injection defences: a hardened default prompt and a pattern guard without a model (`RAG_INJECTION_GUARD`, default `strip`).
- Docker install (`deploy/compose.yaml`): the API and Ollama in containers.
- CI on every pull request: lint, tests, secret scan, and a Docker build with a health check; also startable by hand.
- Recipes in `docs/guides`, rules for contributors and AI assistants in `AGENTS.md`, and a walkthrough notebook.

### Known limits
- One vector store (Chroma) and one model server (Ollama). pgvector, Qdrant, and an OpenAI-compatible provider are planned (#6, #7, #8).

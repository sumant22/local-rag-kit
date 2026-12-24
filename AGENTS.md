# Instructions for contributors and AI assistants

This file is for people and AI coding assistants changing the kit. It holds the layout, the rules that keep the kit safe to change, and what "done" means. Recipes for common changes are in [docs/guides](docs/guides/README.md); a client deployment starts from [examples/client_template](examples/client_template), which has its own `AGENTS.md`.

## What this is

`local-rag-kit` (Python package `local_rag`) is a RAG starter kit: one pipeline (load -> clean -> chunk -> embed -> store -> retrieve -> answer), customized per deployment through configuration, prompt files, and plugins, never by forking. Python 3.12, managed with `uv`; local models through Ollama; Chroma as the vector store.

The value is less the code than the structure and guard rails around it: a clear place for each kind of change, automatic checks, and a measured evaluation that shows whether answers got worse.

## Commands

```powershell
uv sync                                              # install
uv run python -m pytest                              # tests (offline, no Ollama needed)
uv run ruff check . ; uv run ruff format --check .   # lint and format
uv run python -m local_rag config show               # what is active: settings, indexes, prompts, loaders
uv run python -m local_rag index --version v2        # build or update an index (needs Ollama)
uv run python -m local_rag eval --version v2 v3 --baseline   # the evaluation gate (needs Ollama)
```

## Where a change goes

Configuration first, then a plugin, then the kit.

| Change | Where |
|---|---|
| Models, paths, chunk size, k values | a `RAG_` setting (`settings.py`, `.env.example`) |
| Another index | `config/indexes.toml` |
| Answer wording | a prompt-set folder (`src/local_rag/prompts/<name>/`, or `RAG_PROMPTS_DIR`) |
| Who sees which documents | a role in `config/access.toml` (metadata filters); keys in `RAG_API_KEYS` |
| New file type or chunking strategy | `register_loader` / `register_chunker`, in a client plugin (`RAG_PLUGINS`) or one module in `loaders/` / `chunkers/` |
| Model or vector store vendor | one module in `providers/` |

**Kit or client?** Client-specific needs go in the client's repository: configuration first, then a plugin that uses only the public `local_rag` API. Change the kit only when every deployment benefits.

## Layout

```
src/local_rag/
  __init__.py        public API (the only import path for outside code)
  settings.py        all tunables, from RAG_ environment variables / .env; finds the project root
  errors.py          LocalRagError (library code raises it; only cli.py and api.py turn it into exit codes / HTTP errors)
  indexes.py         index profiles from config/indexes.toml; keys recorded on collections
  loaders/           one module per file type (markdown.py, pdf.py, docx.py); registry: register_loader()
  cleaning.py        text cleaning before chunking (PDF running headers/footers)
  chunkers/          one module per strategy (fixed.py, markdown_headings.py, by_section.py); registry: register_chunker();
                     sections.py labels every chunk with its section, whatever the strategy
  providers/         the only place that builds models or stores, one module per vendor: ollama.py, chroma.py,
                     fastembed.py (optional reranker, extra `rerank`); model calls get a timeout and a
                     retry after connection errors here, so callers never see vendor errors for them
  ingestion.py       load_documents() and index_documents(): hashes, incremental updates, batching
  retrieval/         retrieve_documents(), filters, embedding check; methods vector, keyword (BM25), hybrid;
                     registry: register_retriever(); optional reranking (RAG_RERANKER)
  injection.py       prompt-injection guard without a model (RAG_INJECTION_GUARD)
  readiness.py       can it answer now? model server, models, default index (/ready, `check`)
  generation.py      loads prompt sets, answers, and cites passages (answer_with_citations, answer_question)
  prompts/default/   built-in prompt set: system.md, user.md, prompt.toml (data, no code)
  evaluation.py      saved question sets, scoring, and the baseline gate (eval command)
  plugins.py         imports client plugins named in RAG_PLUGINS
  contracts.py       check_loader() / check_chunker(): rules every registered part must keep
  access.py          roles (config/access.toml) as metadata filters; API keys -> callers (shared role keys,
                     personal keys from the users file managed by `keys`)
  querylog.py        query log: one JSON line per answer and per feedback rating
  cli.py             command-line interface; the reference way to run the pipeline
  api.py             HTTP API (FastAPI, optional extra `api`), started by `serve`
  demo.html          demo page served at / by api.py (static, no outside scripts)
```

Elsewhere: `config/` (index profiles, access roles), `evals/` (question sets and their recorded baselines), `tests/` (offline; Ollama replaced by a deterministic fake; `tests/contract/` runs the contract checks on every registered part), `deploy/` (Docker), `docs/guides/` (recipes), `examples/client_template/` (a client repository), `notebooks/` (a walkthrough calling the same library functions as the CLI).

**Two pipelines.** Ingestion (discover -> load -> clean -> chunk -> embed -> store) runs when documents change; the query side (retrieve -> answer) runs per question. Loaders label their text (`text_format`); chunkers use that label, never file suffixes, so loaders and chunkers can be added independently.

**Project root:** relative paths and `.env` resolve against `RAG_PROJECT_ROOT` if set, else this repository when running from a source checkout, else the current folder (a client repository that installs the kit as a dependency).

## Extension points

| What | How | Checked by |
|---|---|---|
| File type | a load function + `register_loader(".ext", load, text_format="markdown" or "plain")` | `check_loader()` (kit: `tests/contract/` with a sample file; client: its own tests) |
| Chunking strategy | a chunk function + `register_chunker("name", chunk)`; chosen with `chunking` in an index profile | `check_chunker()`, run on every registered strategy |
| Index | a table in `config/indexes.toml` | validation on load; `tests/test_indexes.py` |
| Prompt wording | a prompt-set folder; `prompt` in an index profile | validation on load; golden test of the default prompt; prompt fingerprint in eval results |
| Who sees which documents | a role in the access file as metadata filters | validation at server start-up; `tests/test_access.py` |
| Model or vector store | a builder in `providers/<vendor>.py`, registered in `providers/__init__.py`, + a value in the matching `Literal` in `settings.py` + `.env.example` + docs | the evaluation gate |

Every customization point gets the same pieces: where it is changed, an automatic check, the evaluation gate, and a guide recipe.

**Client plugins** are modules in the client's repository listed in `RAG_PLUGINS` (comma-separated). They are imported once, before files are discovered, an index is built, or the CLI parser is created, and they use only the public API, so kit upgrades do not break them. The template's `client_plugins/html_loader.py` is the worked example; `tests/test_client_template.py` runs it end to end.

## Import rules

Each part may import only the parts listed (enforced by `tests/test_architecture.py`):

| Part | May import |
|---|---|
| `errors`, `cleaning` | nothing |
| `settings` | `errors` |
| `indexes`, `plugins` | `errors`, `settings` |
| `contracts` | `errors`, `loaders`, `chunkers` |
| `loaders` | `errors`, `settings`, `cleaning` |
| `chunkers`, `providers` | `errors`, `settings` |
| `ingestion` | `errors`, `settings`, `loaders`, `chunkers`, `providers`, `indexes`, `plugins` |
| `retrieval` | `errors`, `settings`, `providers`, `indexes` |
| `injection` | `errors`, `settings` |
| `generation` | `errors`, `settings`, `providers`, `retrieval`, `indexes`, `injection` |
| `readiness` | `errors`, `settings`, `providers`, `indexes`, `retrieval` |
| `evaluation` | `errors`, `settings`, `generation`, `retrieval`, `indexes` |
| `querylog`, `access` | `errors`, `settings` |
| `cli` | everything except `providers` directly (`loaders` only to list them in `config show`; `api` only inside `serve`, so the CLI works without the `api` extra) |
| `api` | `errors`, `settings`, `generation`, `indexes`, `plugins`, `querylog`, `access`, `readiness` |
| `__init__` | everything (re-exports the public API) |

Vendor SDKs (`langchain_ollama`, `langchain_chroma`, `chromadb`, `ollama`) are used only in `providers/` (exception: `cli` and `api` map Ollama's `ResponseError` to a message). No module inside the package imports the public `local_rag` API. A new part needs a row in this table; change a rule only on purpose and say why in the pull request.

## Rules

1. **Do not weaken checks to make a change pass.** Never delete, skip, or loosen an existing test; never edit or remove an evaluation question, loosen `must_include`, or re-record a baseline to hide a regression. If a test or question is genuinely wrong, fix it in a separate commit and explain why in the pull request. CI flags edited files in `tests/` and `evals/`.
2. **Prove answers did not get worse.** Changing documents, chunking, prompts, models, or retrieval requires re-indexing and `eval --baseline`. A deliberate change that the gate cannot judge (new prompt or model) needs a new baseline (`--record-baseline`) and the comparison in the pull request. A new technique or default enters the kit only with an evaluation result that shows a benefit. See [the evaluation gate](docs/guides/evaluation-gate.md).
3. **Public API only from outside.** Notebooks, client code, and plugins import from `local_rag`; modules inside the package import each other relatively. Public names change only with a CHANGELOG note.
4. **No hard-coded tunables or wording.** Every tunable is a field on `Settings`, read with `get_settings()` at call time (never at import time) and overridable by `RAG_` environment variables or `.env`; a new setting also goes in `.env.example` and the README. Index definitions and prompt text live in their files.
5. **Registries, not if/else chains.** New file types and strategies are registered; each must pass `check_loader` / `check_chunker`.
6. **Only `providers/` builds concrete models or stores** and imports vendor SDKs.
7. **Errors:** library code raises `LocalRagError`, never `SystemExit`; only `cli.py` and `api.py` turn it into messages, exit codes, or HTTP errors.
8. **No secrets, client documents, indexes (`data/chroma/`), model files, `.env` files, or local machine paths in committed files.** Use placeholders such as `<models-dir>` (`tests/test_repo_hygiene.py`). Only public or synthetic sample documents go in `data/`.
9. **Lean:** no folder for a single file, no registry without two implementations or a client need, no empty placeholders, nothing unused; delete what turns out unused.
10. Type hints on public functions; small functions; comments explain *why*, not *what*. Write files as UTF-8 without BOM.

## Workflow

- One focused change per pull request, from a branch named `<type>/<issue#>-<short-name>` (types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `eval`).
- Commit messages and pull request titles follow Conventional Commits: `<type>: <summary in imperative>`. Pull requests are squash-merged.
- Add dependencies with `uv add` and commit `uv.lock`.
- Optional local hooks: `git config core.hooksPath .githooks` (blocks commits and pushes on `main`, runs ruff on staged files).

## Done means

- Tests, lint, and format pass.
- The evaluation gate passed, or the change cannot affect answers (docs, CI, tests only).
- Docs updated where behavior or commands changed (README, guides, this file), and a CHANGELOG entry under "Unreleased".

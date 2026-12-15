# Client repository template

A starting point for one client's deployment of the local-rag kit. The kit stays unchanged; everything client-specific lives in this repository: settings, index definitions, documents, question set, optional prompts, and optional plugins.

```
client_plugins/      your code, only if a need is not covered by configuration
  html_loader.py     example plugin: loads .html/.htm through the public API
config/indexes.toml  your indexes (collection, chunking, documents folder, prompt)
documents/           sample document; replace with the client's documents (never commit real ones)
evals/questions.toml saved questions that prove the answers are right
tests/               checks that your plugins keep the kit's contracts
AGENTS.md            rules for AI assistants working in this repository
.env.example         settings; copy to .env
pyproject.toml       pins the kit to a release tag
```

## Set up

1. Copy this folder to a new repository.
2. In `pyproject.toml`, check the kit release tag (`@v1.0.0`; use the latest release), then run `uv sync`.
3. `Copy-Item .env.example .env` and adjust models and paths. Relative paths are resolved against this folder.
4. Put the client's documents in `documents/` (or point `documents_dir` of an index at another folder) and add that folder to `.gitignore`: client documents and the index (`data/chroma/`) are never committed.
5. Check what is active: `uv run python -m local_rag config show`.

## Use

```powershell
uv run python -m local_rag index --version main
uv run python -m local_rag ask "How long do customers have to request a refund?"
uv run python -m local_rag eval --version main
```

Once the answers have been read and accepted, record the baseline (`eval --version main --record-baseline`, saved as `evals/questions.baseline.json`) and commit it. From then on, `eval --version main --baseline` fails when a question that passed starts failing, or when the prompt, models, or a question changed; run it before every deployment.

## Change things (most needs are configuration)

| Need | Where |
|---|---|
| Models, chunk size, k values | `.env` (every setting: the kit's `.env.example`) |
| Another index (other documents, chunking, prompt) | a table in `config/indexes.toml` |
| Different answer wording | copy the kit's `src/local_rag/prompts/default` to `prompts/<name>`, edit it, set `RAG_PROMPTS_DIR=prompts` and `prompt = "<name>"` on the index |
| Metadata for filtering (department, category) | `_metadata.toml` in the documents folder |
| A new file type | a plugin, below |

## Add a plugin

1. Write a module in `client_plugins/` that imports only `local_rag` (the public API) and registers its part, as `html_loader.py` does with `local_rag.register_loader(...)`. A chunking strategy uses `local_rag.register_chunker(...)`.
2. Add it to `RAG_PLUGINS` in `.env` (comma-separated module names).
3. Add a small sample file and a contract test in `tests/` (`local_rag.check_loader(...)` or `local_rag.check_chunker(...)`), then run `uv run python -m pytest`.
4. Re-index and run `eval --baseline`.

Plugins run with the same rights as the kit: use only code you trust.

## Upgrade the kit

Change the tag in `pyproject.toml`, `uv sync`, then run the tests and `eval --baseline`. Read the kit's CHANGELOG for the versions in between; public API changes are listed there.

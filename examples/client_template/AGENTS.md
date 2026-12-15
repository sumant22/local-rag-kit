# Instructions for AI assistants (client repository)

This repository is one client's deployment of the `local-rag` kit. The kit is installed as a dependency at a release tag (`pyproject.toml`); everything here is client-specific.

## Rules

1. **Never edit the kit's code** (the installed `local_rag` package). Change configuration first (`.env`, `config/indexes.toml`, `prompts/`), then add a plugin in `client_plugins/`. If the kit itself must change, describe the need for the kit's maintainers instead.
2. **Plugins use only the public API:** `import local_rag`, then `local_rag.register_loader(...)` or `local_rag.register_chunker(...)`. Never import `local_rag.<submodule>`; those may change between kit versions.
3. **Every plugin has a contract test** in `tests/` with a small sample file (`local_rag.check_loader(...)` / `local_rag.check_chunker(...)`).
4. **Do not weaken checks.** Never loosen a test or an evaluation question, or re-record the baseline to hide a regression. Deliberate changes to tests, questions, or the baseline are explained in the pull request.
5. **Prove answers did not get worse:** after changing documents, chunking, prompts, or models, re-index and run `uv run python -m local_rag eval --version main --baseline`. Record the first baseline with `--record-baseline` once the answers have been read and accepted.
6. **No client documents, indexes (`data/`), or `.env` in Git.**

## Commands

```powershell
uv run python -m pytest                            # plugin contract tests
uv run python -m local_rag config show             # what is active
uv run python -m local_rag index --version main
uv run python -m local_rag eval --version main --baseline
```

Recipes for each kind of change are in the kit's `docs/guides/`.

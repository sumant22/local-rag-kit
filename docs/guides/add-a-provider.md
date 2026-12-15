# Add a provider (model or vector store)

Providers are the only code that builds concrete models or stores; the rest of the kit uses LangChain interfaces (`BaseChatModel`, `Embeddings`, `VectorStore`). Providers live in the kit, not in client plugins, because they bring dependencies and settings.

## Steps

1. Add the dependency: `uv add langchain-<vendor>` (commit `uv.lock`).
2. One module per vendor, `src/local_rag/providers/<vendor>.py`, with builder functions that take `Settings`, as [ollama.py](../../src/local_rag/providers/ollama.py) does. Import the vendor SDK inside the function, so other setups do not need it.
3. Register the builders in the dictionaries in [providers/\_\_init\_\_.py](../../src/local_rag/providers/__init__.py) (`CHAT_PROVIDERS`, `EMBEDDING_PROVIDERS`, or the vector store ones).
4. Add the value to the matching `Literal` in `settings.py` (`llm_provider`, `embedding_provider`, `vector_store_provider`), plus any new settings. Secrets such as API keys come from `.env` and are never committed; `config show` hides settings whose names contain `key`, `token`, `secret`, or `password`.
5. Document the settings in `.env.example` and the README; add the vendor SDK to the "providers only" rule in `tests/test_architecture.py`.
6. Test that the setting selects the builder (offline). Then a real run: a new embedding model needs a re-index (vectors from different models are not comparable, and the kit refuses to query an index built with other embeddings), then [the evaluation gate](evaluation-gate.md), which fails on purpose because the model changed. Record the comparison in the pull request, and a new baseline if the provider becomes the default.

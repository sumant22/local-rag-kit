# Add an index

An index is a named set of documents, split one way, stored in one collection. Indexes are configuration: a table in `config/indexes.toml` (or the file named by `RAG_INDEXES_FILE`), no code.

## Steps

1. Add a table; its name is what `--version` takes:

   ```toml
   [indexes.policies]
   description = "Policy documents, split at headings"
   collection = "client_policies"              # unique per index
   chunking = "markdown_headings"              # a registered strategy (`config show` lists them)
   contextual = false                          # optional; true embeds title + section with each chunk
   documents_dir = "<policies-dir>"            # optional; default RAG_DOCUMENTS_DIR
   sources = ["refunds.md", "pdf/terms.pdf"]   # optional; default: every supported file
   prompt = "default"                          # optional prompt set
   ```

2. Check it: `uv run python -m local_rag config show` (validation errors name the table and key).
3. Build it: `uv run python -m local_rag index --version policies`. Later runs update only changed files; `--full` rebuilds.
4. Try it: `retrieve --version policies "..."` and `ask --version policies "..."`.
5. Add questions for it to the question set (`versions = ["policies"]` limits a question to this index) and record a new baseline: see [the evaluation gate](evaluation-gate.md).

## Metadata for filtering

A `_metadata.toml` in the documents folder adds fields to the chunks of listed files (`[files."refunds.md"]` then `department = "claims"`); query with `ask --filter department=claims`. Changing it updates the affected chunks on the next `index` run.

## Checked by

Validation when the file is loaded; `tests/test_indexes.py` for the kit's own file. Changing `chunking`, `contextual`, `sources`, or `documents_dir` changes the chunks or their embeddings: re-index and run the gate.

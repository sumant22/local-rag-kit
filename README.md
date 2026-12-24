# local-rag-kit

A local-first RAG (retrieval-augmented generation) starter kit: ask questions about your own documents and get answers with page-level citations, using models that run on your own machine. One pipeline, customized per deployment through configuration, prompt files, and plugins, never by forking. Every default is backed by a measured evaluation, and a baseline gate tells you when a change makes answers worse.

```text
> uv run python -m local_rag ask --version v2 "How long must checked baggage be delayed before benefits apply?"

Answer:
If checked baggage is delayed for at least twelve hours, the plan reimburses essential clothing and toiletries up to $300 per trip.

Sources:
  [1] travel_handbook.md, section "Delayed baggage"
```

**Contents:** [Why](#why) · [Features](#features) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Use your own documents](#use-your-own-documents) · [Other models](#other-models) · [Configuration](#configuration) · [HTTP API and demo page](#http-api-and-demo-page) · [Docker](#docker) · [Evaluation](#evaluation) · [Customizing and extending](#customizing-and-extending) · [Security](#security) · [Results](#results) · [Strengths and limits](#strengths-and-limits) · [FAQ](#faq) · [Troubleshooting](#troubleshooting) · [Disclaimer](#disclaimer) · [License](#license)

## Why

Most RAG demos answer the easy question once and stop there. Building one for real documents raises harder ones:

- The documents are confidential and cannot be sent to a cloud API.
- Every deployment needs something slightly different (file types, wording, who may see what), and a fork per client becomes unmaintainable.
- Nobody knows whether a change (new prompt, bigger model, other chunk size) made answers better or worse.
- Retrieved documents are untrusted input: a document can carry instructions aimed at the model.

This kit answers those with a small, tested pipeline that runs fully offline, clear places for each kind of change, and an evaluation that is part of the workflow rather than an afterthought.

## Features

- **Local and private:** documents, embeddings, vector search, and answers stay on your machine ([Ollama](https://ollama.com/) + [Chroma](https://www.trychroma.com/)). No remote API is configured.
- **Documents:** Markdown, text-based PDF (one document per page, running headers and footers removed), and Word `.docx` (headings and tables kept), also in subfolders. More file types through a plugin.
- **Incremental indexing:** only new, changed, or deleted files are re-processed (content hashes); batched embedding with progress; an unreadable file is reported and skipped, not fatal.
- **Answers with citations:** each passage given to the model is cited by source, page, and section; a fixed refusal message when the documents do not contain the answer.
- **Metadata filters:** tag files (`department`, `year`, ...) and search only matching chunks.
- **Retrieval options:** vector (default), keyword (BM25), hybrid, and an optional local reranker, each measured.
- **Evaluation gate:** saved question sets with required facts and unsupported questions; `eval --baseline` fails on a regression and on any silent change to the prompt, models, or questions.
- **Built to be extended:** index profiles, prompt sets, and `RAG_` settings are configuration; file types, chunking strategies, and retrieval methods are registered; client plugins use only the public API and are checked by contracts.
- **Serving:** CLI, HTTP API with a demo page, API keys mapped to roles that limit which documents each key can search, a query log with feedback ratings, and a Docker install.
- **Prompt-injection defences:** a hardened prompt and a pattern guard that keeps known injection phrasings away from the model.

## Quick start

Requirements: [Python 3.12](https://www.python.org/) via [uv](https://docs.astral.sh/uv/), [Git](https://git-scm.com/), and [Ollama](https://ollama.com/download). About 6 GB of disk for the two models and 8 GB of free memory for the default answer model. Development and measurements were done on Windows 11 (PowerShell); CI runs the tests on Linux, and the commands are the same there (`ollama serve` instead of the PowerShell script).

```powershell
git clone https://github.com/sumant22/local-rag-kit.git
cd local-rag-kit
uv sync                          # create .venv and install dependencies
```

Start Ollama in its own terminal and leave it open, then download the two models once:

```powershell
.\start-ollama.ps1               # or: ollama serve (the desktop app also works)
ollama pull qwen2.5:7b           # answers (~4.7 GB)
ollama pull nomic-embed-text     # embeddings (~270 MB)
```

In a second terminal, index the sample documents and ask:

```powershell
uv run python -m local_rag index --version v2
uv run python -m local_rag ask --version v2 "How long must checked baggage be delayed before benefits apply?"
uv run python -m local_rag ask --version v2 --k 3 "Compare the trip-delay and delayed-baggage benefits."
uv run python -m local_rag ask --version v2 "Where should I keep valuables in my car?"   # answered from the PDF, cited by page
uv run python -m local_rag retrieve --version v2 "Where should I keep valuables in my car?"  # the passages search finds, no answer
uv run python -m local_rag config show                           # every active setting, index, prompt, loader
uv run python -m local_rag check                                 # model server, models, default index: ready?
uv run python -m local_rag keys add anita --role travel          # a personal API key (shown once); keys list / revoke
```

The samples in `data/documents/` are a fictional travel-insurance handbook and a public National Park Service PDF. `start-ollama.ps1` takes the model folder from `-ModelsDir`, else `OLLAMA_MODELS`, else Ollama's default, and stops with a clear message if port 11434 is already taken.

The notebook `notebooks/local_rag_walkthrough.ipynb` walks through the same steps with intermediate results (select the project's `.venv` kernel; Ollama must be running).

## How it works

```text
Ingestion (when documents change)                  Query (per question)
documents -> load -> clean -> chunk -> embed -> Chroma -> retrieve top k -> prompt + passages -> answer + citations
```

1. **Load:** one loader per file type turns files into text documents with metadata (source, page, section).
2. **Clean:** PDF lines repeated at the page edges on most pages (running headers, footers, page numbers) are removed.
3. **Chunk:** text is split into chunks (`fixed`: 500 characters with 80 overlap by default; or at headings or section starts). Every chunk is labeled with its section.
4. **Embed and store:** chunks are embedded with `nomic-embed-text` and stored in a Chroma collection per index. Chunk IDs are `<path>::<content hash>::<n>`, so editing one file never touches another file's chunks.
5. **Retrieve:** the question is embedded and the nearest chunks are found (optionally filtered by metadata, mixed with keyword search, or reranked).
6. **Answer:** the top chunk (or top `k`) goes to the answer model with a prompt that requires answers from the excerpts only and a fixed refusal message otherwise. The reply lists each passage as a numbered source.

Each index records its embedding model and chunk settings; querying an index built with other embeddings is refused with the command that rebuilds it. Code layout, import rules, and extension points: [AGENTS.md](AGENTS.md).

## Use your own documents

Put files in `data/documents/` (or point `RAG_DOCUMENTS_DIR` at another folder) and run `index` again. It is incremental:

```powershell
uv run python -m local_rag index --version v2          # only new, changed, or deleted documents
uv run python -m local_rag index --version v2 --full   # rebuild the whole collection
```

It prints what happened per document (Added, Updated, Deleted, Unchanged, Skipped for duplicates, Failed for unreadable files) and the chunk counts. A full rebuild happens automatically when the embedding model or chunk settings changed. Large folders are embedded in batches with a progress line and an estimate of the time left; a run stopped part-way (Ctrl+C, Ollama stopped) removes partly stored documents and continues with the rest next time. Unreadable files are listed with the reason, the others are still indexed, and the command exits with code 1 so scheduled runs notice (`RAG_ON_FILE_ERROR=stop` aborts at the first one instead).

**Supported files:** `.md`, `.pdf`, `.docx`, also in subfolders (`RAG_INCLUDE_SUBFOLDERS=false` reads only the top level). Hidden files and Word lock files are skipped.

- **PDF:** text only, one document per page; scanned (image-only) PDFs are not supported. Sections come from the PDF's outline (bookmarks); without one, citations give the page only.
- **Markdown:** one document per file; headings give sections.
- **DOCX:** body paragraphs and tables in reading order; Word headings become sections; headers, footers, footnotes, and comments are not read.

**Indexes** are defined in [config/indexes.toml](config/indexes.toml), one table per index; the table name is what `--version` takes. Adding one needs no code:

```toml
[indexes.policies]
description = "Company policies"
collection = "policies"             # vector store collection, unique per index
chunking = "fixed"                  # or markdown_headings, sections
documents_dir = "<policies-dir>"    # optional; default RAG_DOCUMENTS_DIR
# sources = ["leave.pdf"]           # optional: only these files
# retrieval = "hybrid"              # optional: vector (default), keyword, hybrid
# contextual = true                 # optional: embed each chunk with its title and section
# prompt = "default"                # optional: prompt set name
```

**Metadata and filters:** give files extra metadata in `_metadata.toml` inside the documents folder, keyed by the file's path in that folder, then filter with `--filter` (repeatable; all keys must match, a key given twice matches either value):

```toml
[files."travel_handbook.md"]
department = "claims"
year = 2026
```

```powershell
uv run python -m local_rag ask --version v2 --filter department=claims "How long must checked baggage be delayed?"
```

**More context:** `ask` sends the single best chunk to the model by default, which keeps small models focused. Use `--k 3` (or `RAG_ANSWER_K`) when a question needs several passages; more context can improve completeness but adds noise and time.

## Other models

Any model Ollama serves can be used by name:

```powershell
$env:RAG_CHAT_MODEL = 'llama3.2:3b'          # faster, smaller, weaker; for machines with little memory
uv run python -m local_rag ask --version v2 "..."
```

- **Answer model** (`RAG_CHAT_MODEL`, default `qwen2.5:7b`): changing it needs no re-index. Re-run the evaluation; the gate fails on purpose because the model changed, so you compare the answers and record a new baseline if the new model is better.
- **Embedding model** (`RAG_EMBEDDING_MODEL`, default `nomic-embed-text`): changing it makes existing indexes incompatible; re-index with `--full`.
- **Another vendor** (OpenAI, Azure, a hosted vector store, ...): the code is written against LangChain interfaces, and only `src/local_rag/providers/` builds concrete models, so a vendor is one module plus a setting value. None other than Ollama, Chroma, and the optional FastEmbed reranker ships today. Recipe: [Add a provider](docs/guides/add-a-provider.md). A cloud model sends retrieved passages to that vendor, which ends the "local" guarantee.

## Configuration

Settings come from `RAG_` environment variables, then a `.env` file in the project root, then built-in defaults; no `.env` is needed for the defaults. [.env.example](.env.example) lists every setting with its default and a short explanation:

```powershell
Copy-Item .env.example .env      # then edit only the lines you need
```

The most used ones:

| Setting | Default | What it does |
|---|---|---|
| `RAG_DOCUMENTS_DIR` | `data/documents` | folder to index (indexes can set their own) |
| `RAG_CHAT_MODEL` / `RAG_EMBEDDING_MODEL` | `qwen2.5:7b` / `nomic-embed-text` | Ollama model names |
| `RAG_OLLAMA_BASE_URL` | Ollama's default | another Ollama server |
| `RAG_MODEL_TIMEOUT` / `RAG_MODEL_RETRIES` | `120` / `1` | seconds before a model call is given up; retries after a connection error |
| `RAG_OLLAMA_KEEP_ALIVE` | Ollama's (5 min) | how long a model stays loaded after a call, e.g. `30m`, `-1` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `500` / `80` | characters per chunk (re-index after a change) |
| `RAG_RETRIEVE_K` / `RAG_ANSWER_K` | `3` / `1` | chunks shown by `retrieve` / sent to the model by `ask` |
| `RAG_DEFAULT_COLLECTION_VERSION` | `v2` | index used when `--version` is omitted |
| `RAG_RETRIEVAL_METHOD` | `vector` | `vector`, `keyword`, or `hybrid` |
| `RAG_RERANKER` | `none` | `fastembed` reorders candidates with a local cross-encoder (extra `rerank`) |
| `RAG_PDF_STRIP_HEADERS` | `true` | remove PDF running headers and footers |
| `RAG_PROMPTS_DIR` | none | folder with your own prompt sets |
| `RAG_PLUGINS` | none | client plugin modules to import |
| `RAG_API_KEYS` | none | shared role keys `role:key,...`; with these or any user, the API needs a key |
| `RAG_API_USERS_FILE` | `data/api_users.toml` | personal keys (hashed), managed with `keys add/list/revoke` |
| `RAG_MAX_QUESTION_CHARS` / `RAG_MAX_ANSWER_K` / `RAG_MAX_REQUEST_BYTES` | `1000` / `10` / `65536` | input limits: longest question, most passages per answer, largest API request body |
| `RAG_QUERY_LOG` | `metadata` | `metadata`, `full` (also question and answer text), or `off` |
| `RAG_INJECTION_GUARD` | `strip` | `strip`, `remove`, `flag`, or `off` |

Unknown `RAG_` keys and invalid values stop the CLI with a one-line error naming the setting. Relative paths resolve against the project root, so commands work from any folder. `config show` prints every value (secret-looking ones masked).

## HTTP API and demo page

```powershell
uv sync --extra api
uv run python -m local_rag serve            # http://127.0.0.1:8000, interactive docs at /docs
```

Open http://127.0.0.1:8000 for the demo page: ask a question, pick an index, see the answer with its sources, and rate it. The page is one static file with no outside scripts and calls the same endpoints as any client app.

| Endpoint | What it does |
|---|---|
| `GET /` | the demo page |
| `GET /health` | status, version, and model names (the server is up) |
| `GET /ready` | the model server answers, both models are installed, the default index is built; 503 with the failed checks if not |
| `GET /indexes` | the configured indexes |
| `POST /ask` | `{"question", "version"?, "k"?, "filters"?}` -> `answer`, `abstained`, `citations` (source, page, section), `query_id`, `injection_flags` |
| `POST /feedback` | `{"query_id", "rating": "up" or "down", "comment"?}` -> 204 |

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/ask -ContentType application/json `
  -Body '{"question": "How long must checked baggage be delayed before benefits apply?", "version": "v2"}'
```

Errors return `{"detail": "..."}`: 400 for requests the pipeline cannot serve (unknown index, index not built), 401 for a missing or unknown key, 403 for a filter outside the key's role, 413 for a request body over `RAG_MAX_REQUEST_BYTES`, 422 for a malformed request or a question or `k` over its limit (`RAG_MAX_QUESTION_CHARS`, `RAG_MAX_ANSWER_K`), 503 when Ollama is unreachable or a model is missing, 504 when the model does not answer within `RAG_MODEL_TIMEOUT`. A connection error is retried once before it is reported; a failed question is recorded in the query log with the kind of failure. Indexing stays a CLI command. API keys and roles: [Security](#security).

## Docker

The API and Ollama in containers, on any machine with Docker Desktop (Windows: with WSL 2) or Docker Engine; nothing else is installed on the host:

```powershell
docker compose -f deploy/compose.yaml up -d --build                              # first run downloads the models (~5 GB)
docker compose -f deploy/compose.yaml run --rm app local-rag index --version v2  # index the documents
```

Then open http://127.0.0.1:8000. Documents are mounted read-only (`DOCUMENTS_DIR` in `deploy/.env`), models and the index live in volumes, and the API is published on 127.0.0.1 only. `qwen2.5:7b` needs about 5.5 GB inside the container; Docker Desktop on Windows gives its VM half the machine's memory, so a 16 GB Windows laptop is slow (20-60 s per answer) and better served by the plain `uv run` setup. Details, including copying models into the volume without a download: [Run with Docker](docs/guides/docker.md).

## Evaluation

Tests prove the code runs; the evaluation proves the answers are still right.

```powershell
uv run python -m pytest                                          # offline tests, no Ollama needed (seconds)
uv run python -m local_rag eval --version v2 v3                  # ask the saved questions, score the answers
uv run python -m local_rag eval --version v2 v3 --baseline       # the gate: compare with the recorded baseline
uv run python -m local_rag eval --version v2 v3 --retrieval-only # rank the evidence only, no answer model (fast)
uv run python -m local_rag eval --version v2 --id E1 E5          # only some questions
```

A question set ([evals/handbook.toml](evals/handbook.toml); format described at its top) lists, per question, the evidence retrieval should find, the facts the answer must contain (with accepted spellings), optional text it must not contain, and unsupported questions that must be declined. The report shows pass or fail per run, whether the evidence reached the model's context or was retrieved at all (a ranking miss versus a retrieval miss), missing facts, over-refusals, and timing. `--retrieval-only` reports the rank of the evidence and the mean reciprocal rank in about half a second per question, so retrieval changes can be compared before the slower answer run.

**The gate:** `--baseline` compares the run with the baseline recorded next to the set (`evals/handbook.baseline.json`) and exits with status 1 when a run that passed now fails, or when the prompt, models, settings, or a question changed since the baseline, so a check cannot be weakened silently. A deliberate change records a new baseline with `--record-baseline`. Details: [The evaluation gate](docs/guides/evaluation-gate.md).

**Your own questions:** copy `evals/handbook.toml`, write 20-50 questions your users really ask (including some the documents cannot answer), run them with `--set <file> --version <index>`, read the failing answers, then record a baseline. Matching is by text, so read answers before concluding anything.

## Customizing and extending

Configuration first, then a plugin, then the kit itself.

| I want to... | How | Code? |
|---|---|---|
| Index other documents, or the same ones another way | [Add an index](docs/guides/add-an-index.md) | no |
| Change how answers are worded | [Change the prompt](docs/guides/change-the-prompt.md): copy `src/local_rag/prompts/default`, edit, set `RAG_PROMPTS_DIR` and `prompt` on the index | no |
| Control who can see which documents | [Access control](docs/guides/access-control.md) | no |
| Read a new file type | [Add a loader](docs/guides/add-a-loader.md) (`register_loader`, in a plugin) | yes |
| Split documents differently | [Add a chunker](docs/guides/add-a-chunker.md) (`register_chunker`) | yes |
| Use another model vendor or vector store | [Add a provider](docs/guides/add-a-provider.md) | yes, in the kit |

**One repository per deployment.** A client deployment lives in its own repository that installs the kit at a release tag and keeps everything client-specific: `.env`, index profiles, documents, a question set, prompt sets, and plugins. Upgrading the kit is a deliberate tag change. Start from [examples/client_template](examples/client_template); its README is the step-by-step guide and its HTML loader plugin is a worked example. Plugins are listed in `RAG_PLUGINS`, use only the public `local_rag` API, and are checked with `check_loader` / `check_chunker`. Plugins run with full rights: list only trusted code.

**Working with an AI coding assistant:** [AGENTS.md](AGENTS.md) gives it the layout, import rules, and guard rails (never weaken a test or eval question, prove answers did not get worse). CI flags pull requests that edit existing tests or eval files.

## Security

- **Network:** the API listens on 127.0.0.1 by default. Without API keys it is open to anyone who can reach it (the server warns at start). Before opening it to a network, set `RAG_API_KEYS` and put HTTPS (a reverse proxy) in front.
- **API keys and roles:** one key per person with `local-rag keys add <name> --role <role>` (stored only as a hash in the git-ignored `data/api_users.toml`; `keys revoke` takes effect without a restart, and the query log names the user), or shared role keys in `RAG_API_KEYS=role:key,role:key` (at least 20 characters). Keys are sent in the `X-API-Key` header. Each role in [config/access.toml](config/access.toml) is a set of metadata filters, for example `filters = { department = ["hr", "all"] }`; a key searches only matching chunks, chunks without that metadata are hidden, and request filters can narrow a role but not widen it. Full access must be explicit (`all_documents = true`). This is document-level filtering by metadata you assign, not per-user permissions from a directory.
- **Input limits:** questions over `RAG_MAX_QUESTION_CHARS` (1,000 characters), `k` over `RAG_MAX_ANSWER_K` (10), and API request bodies over `RAG_MAX_REQUEST_BYTES` (64 KB) are refused before retrieval or the model runs, so one oversized request cannot occupy the model. There is no rate limit yet (#14): until then, limit request rates in the reverse proxy.
- **Prompt injection:** retrieved documents are untrusted input. The default prompt puts excerpts in tags and tells the model that only the system message gives instructions. The guard (`RAG_INJECTION_GUARD=strip`) finds passages addressed to the model ("ignore previous instructions", "note to the AI assistant", ...; patterns in `RAG_INJECTION_PATTERNS`), hides them from the model, and reports answer text copied from them (`injection_flags`). It catches known phrasings, not reworded attacks: index only documents from sources you trust.
- **Query log:** `data/logs/queries.jsonl` records time, index, filters, retrieved chunk IDs, sources, latency, and ratings, but **no question or answer text** unless `RAG_QUERY_LOG=full`. It is never rotated or deleted by the kit; plan retention.
- **Repository hygiene:** `.env`, indexes, logs, and client documents are git-ignored; CI runs a secret scan (gitleaks) and a test that rejects local machine paths in committed files.

## Results

Measured on a CPU-only laptop (Intel Core Ultra 5 225H, 16 GB RAM, Windows 11) with the defaults: `qwen2.5:7b`, `nomic-embed-text`, fixed 500-character chunks, vector retrieval, the top chunk sent to the model, temperature 0.

| Question set | Corpus | Runs passed | Notes |
|---|---|---:|---|
| `handbook` | sample handbook + NPS PDF, indexes `v2` and `v3` | 32/32 | 16 questions per index, including questions to decline |
| `injection` | a synthetic document whose sections carry instructions aimed at the model | 12/12 | 8/12 with the hardened prompt alone; the guard closes the rest |
| `irs_small` | 3 IRS publications, 57 pages, 584 chunks | 10/13 | |
| `irs_full` | 40 IRS publications (2,398 pages) + 8 UK-government DOCX, 29,173 chunks | 20/23 | remaining failures: evidence not ranked first or not retrieved, and one answer that drops a limit |

**Speed and size:** answers take about 9 s with `qwen2.5:7b` (about 4 s with `llama3.2:3b`; the first answer after loading the model about 20 s). Retrieval stays about 0.5 s from 584 to 29,173 chunks. Indexing runs at about 5-7 chunks per second on the CPU, so the full IRS corpus took 1.5 hours once; after that only changed files are re-embedded. Chroma needs about 7 MB per 1,000 chunks; indexing peaked at under 0.5 GB of Python memory.

**What was measured and not adopted** (each available as an option):

| Technique | Result on the IRS pilot | Default |
|---|---|---|
| `qwen2.5:7b` instead of `llama3.2:3b` | 29/36 against 26/36 runs; over-refusals 2 against 6; about twice as slow | adopted |
| Hybrid retrieval (BM25 + vector) | evidence ranked first less often (3 against 6 of 10); fewer correct answers | not adopted |
| Local reranker (cross-encoder) | evidence ranked first more often, but answers did not improve; +0.7 s per query | not adopted |
| Section chunking | right section in citations; no retrieval or answer gain | not adopted |
| Contextual chunking (title and section embedded with each chunk) | evidence ranked first less often | not adopted |
| PDF header and footer removal | cleaner chunks, evaluation unchanged | adopted |

These are small question sets (13-32 runs) on one machine; treat them as evidence for the defaults, not as benchmarks. Run your own questions on your own documents.

<details>
<summary>Rebuild the IRS pilot corpus</summary>

The IRS files are U.S. government publications (public domain), downloadable from `https://www.irs.gov/pub/irs-pdf/<file>.pdf`. They are not committed, and the IRS revises them, so current downloads can give slightly different results.

Files: i1041, i1065, p3, p15, p15a, p54, p334, p463, p501, p519, p525, p530, p534, p541, p542, p550, p557, p559, p560, p570, p571, p575, p583, p584, p584b, p590a, p590b, p596, p721, p901, p904, p908, p915, p938, p939, p946, p963, p970, p974, p1075. The `irs_full` questions also use public UK-government `.docx` guidance in a `docx` subfolder.

```powershell
New-Item -ItemType Directory -Force data\corpora
New-Item -ItemType Junction -Path data\corpora\irs -Target <irs-corpus-dir>   # or copy the files to data\corpora\irs
uv run python -m local_rag index --version irs_small
uv run python -m local_rag eval --set evals/irs_small.toml --version irs_small --baseline
```

</details>

## Strengths and limits

**Strengths**

- Runs offline on an ordinary laptop; no data leaves the machine.
- Small and readable: one pipeline, a few thousand lines of Python, LangChain interfaces at the edges.
- Change by configuration first; plugins and providers have one obvious place and automatic checks.
- Evaluation is built in, and the gate makes silent quality regressions hard.
- Defaults chosen by measurement, with the rejected options kept as settings.

**Limits**

- **Answer quality depends on retrieval.** Most remaining failures are passages not ranked first; a larger model did not fix them. Expect to write questions for your documents and tune from there.
- **CPU speed:** about 9 s per answer with the default model and 5-7 chunks per second when indexing. A GPU helps a lot; small machines can use `llama3.2:3b`.
- **Text only:** no OCR for scanned PDFs, no images or charts, DOCX headers and footnotes not read; tables become plain text rows.
- **Single-turn questions:** no chat history or follow-up questions; no streaming answers.
- **One vector store today: Chroma**, on local disk, which suits one server and corpora up to tens of thousands of chunks (measured at 29,173). There is no multi-node or high-availability setup yet. Server databases are next: pgvector/PostgreSQL ([#6](https://github.com/sumant22/local-rag-kit/issues/6)) and Qdrant ([#7](https://github.com/sumant22/local-rag-kit/issues/7)). Indexing is a CLI command, not an API endpoint.
- **One model server today: Ollama.** An OpenAI-compatible provider (llama.cpp, vLLM, LM Studio, hosted services) is planned ([#8](https://github.com/sumant22/local-rag-kit/issues/8)).
- **Access control is metadata filtering** with static API keys, not user accounts or SSO.
- **Prompt-injection guard** catches known phrasings only (1 of 10 reworded attacks in a test).
- **Evaluation matches text**, so it is a regression signal, not a judge of quality; there is no LLM-as-judge.
- With `fixed` chunks, a chunk spanning two sections is cited with the first section (`sections` chunking fixes this).
- Developed and measured on Windows; Linux runs the tests and Docker image in CI; macOS is untested.

## FAQ

**Do I need a GPU?** No. Everything was measured on a CPU-only laptop. A GPU makes answers and indexing much faster.

**Can it answer from several documents at once?** Yes, with `--k 3` (or more): the top passages from any documents go to the model, each cited. The default of one passage keeps small models focused.

**Why does it say it could not find the answer when the answer is in my files?** Usually the passage was not ranked first. Run `retrieve` with the same question to see what search finds, try `--k 3`, and check with `eval --retrieval-only` whether another chunking or retrieval method ranks your evidence higher.

**Can I use OpenAI, Claude, or another hosted model?** Not out of the box: add a provider module ([Add a provider](docs/guides/add-a-provider.md)). Remember that the retrieved passages then leave your machine.

**How many documents can it handle?** Measured up to 2,398 pages (29,173 chunks) with flat query time. Indexing time grows linearly; plan for the first full build.

**Is it production-ready?** It is a starter kit for a deployment you control: tested, configurable, with an API, access roles, logging, and Docker. Today it runs on one server with Chroma and Ollama; server databases and other model servers are the next releases (see Limits). You still own the deployment around it: HTTPS, backups, monitoring, and evaluating it on your documents.

**Can I use it commercially?** Yes, under the Apache License 2.0. Check the licenses of the models you run.

## Troubleshooting

**First step for any problem:** `uv run python -m local_rag check` says whether the model server answers, whether both models are installed, and whether the default index is built, with what to do for each failure.

**Port 11434 is in use / bind error:** only one Ollama server can run. The desktop app may already run one; quit it from the system tray (or `taskkill /F /IM "ollama app.exe" /T`), check with `netstat -ano | Select-String ':11434'`, then start `.\start-ollama.ps1` once.

**Model not found (404) or `ollama list` is empty:** the server is reachable but looks at another model folder. Check `Invoke-RestMethod http://127.0.0.1:11434/api/tags`, set `OLLAMA_MODELS` as a user environment variable to the folder you downloaded into (so the app and the script agree), restart the server, or pull the models again.

**"An Application Control policy has blocked this file" (Windows Smart App Control):** it can block the unsigned launcher in `.venv`. Build the environment from the signed python.org interpreter and make uv prefer it:

```powershell
winget install --id Python.Python.3.12 -e --scope user
Remove-Item -Recurse -Force .venv
uv venv --python "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
uv sync
New-Item -ItemType Directory -Force "$env:APPDATA\uv" | Out-Null
Set-Content -Encoding utf8 "$env:APPDATA\uv\uv.toml" 'python-preference = "system"'
```

Run tests with `uv run python -m pytest` if the `pytest.exe` launcher is blocked. Smart App Control can also block the Go toolchain that pre-commit uses for gitleaks: `$env:SKIP='gitleaks'; uv run pre-commit run --all-files` (CI still runs the secret scan). It can also block a newly released package's DLL (seen with `grpcio`, which Chroma imports): in a client project, which resolves its own versions, pin the version from the kit's `uv.lock`, for example `uv add "grpcio==1.85.1"`.

**Error 504 or "did not answer within 120 s":** the model is overloaded or still loading (the first answer after an idle period loads it again). Try again; on a slow machine raise `RAG_MODEL_TIMEOUT`, and set `RAG_OLLAMA_KEEP_ALIVE=30m` so the model stays loaded between questions.

**Changed the embedding model or chunk size and `ask` refuses the index:** run the `index --version <name>` command it prints; incompatible indexes are rebuilt, not queried.

## Disclaimer

Answers are generated by a language model and can be wrong or incomplete, even when they cite a source. Check important answers against the cited passage. Do not use it for legal, tax, medical, or financial advice without review by a qualified person, and evaluate it on your own documents and questions before you rely on it. The software is provided "as is", without warranty of any kind, under the Apache License 2.0 (sections 7 and 8).

## Contributing

Issues and pull requests are welcome. Read [AGENTS.md](AGENTS.md) first: it holds the layout, the rules, and what "done" means (tests, lint, and the evaluation gate when answers can change). Changes are recorded in [CHANGELOG.md](CHANGELOG.md).

## License

[Apache License 2.0](LICENSE). The sample `data/documents/nps_visitor_safety.pdf` is a U.S. National Park Service publication (public domain; credit: National Park Service; this project is not affiliated with or endorsed by the National Park Service); the travel handbook, the injection test document, and `data/samples/` are fictional and written for this project.

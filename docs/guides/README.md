# Guides: how to change and extend the kit

Short recipes for the common changes, written for people and AI assistants. Each one says where the change goes, what checks it, and how to prove the answers did not get worse. Read [AGENTS.md](../../AGENTS.md) once for the layout and import rules.

| I want to... | Guide | Code change? |
|---|---|---|
| Index other documents, or the same documents another way | [Add an index](add-an-index.md) | no, configuration |
| Change how answers are worded | [Change the prompt](change-the-prompt.md) | no, prompt files |
| Read a new file type | [Add a loader](add-a-loader.md) | yes, a plugin |
| Split documents differently | [Add a chunker](add-a-chunker.md) | yes, a plugin |
| Use another model or vector store | [Add a provider](add-a-provider.md) | yes, in the kit |
| Install with Docker, reuse models, size the machine | [Run with Docker](docker.md) | no |
| Control who can see which documents (API keys, roles) | [Access control](access-control.md) | no, configuration |
| Prove a change did not make answers worse | [The evaluation gate](evaluation-gate.md) | no |

**Kit or client?** Client-specific needs go in the client's repository ([examples/client_template](../../examples/client_template)): configuration first, then a plugin that uses only the public `local_rag` API. Change the kit itself only when every client benefits; such a change needs tests, the evaluation gate, and a CHANGELOG entry.

**Every change ends the same way:**

1. `uv run python -m pytest` (offline, no Ollama needed).
2. If answers can change (documents, chunking, prompt, model, retrieval): re-index, then `eval --baseline` ([the gate](evaluation-gate.md)).
3. Never edit an existing test, question, or baseline to make a change pass. If one is wrong, fix it in its own commit and say why in the pull request; CI flags these files for the reviewer.

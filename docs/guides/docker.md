# Run the kit with Docker

`deploy/compose.yaml` starts three services: `ollama` (the model server), `ollama-pull` (downloads missing models once, then exits), and `app` (the API and demo page). Commands run from the repository folder.

## Start, index, ask

```powershell
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml run --rm app local-rag index --version v2
```

Open http://127.0.0.1:8000. Any CLI command works the same way: `docker compose -f deploy/compose.yaml run --rm app local-rag <command>`.

- Stop: `docker compose -f deploy/compose.yaml stop` (or `down`; both keep the models and the index, which live in the volumes `local-rag_ollama-models` and `local-rag_chroma`).
- After `git pull` or a new release: `up -d --build` again; re-run `index` if the release notes say so.
- Logs: `docker compose -f deploy/compose.yaml logs -f app` (or `ollama`).
- Health: `docker compose -f deploy/compose.yaml ps` shows `app` as healthy only when it can answer (`/ready`: model server, models, and default index). Right after the first `up` it stays unhealthy until the `index` run; `docker compose -f deploy/compose.yaml run --rm app local-rag check` lists what is missing. The image's own check, used when it runs without compose, only tests that the server is up (`/health`).

## Settings

Put them in `deploy/.env` (git-ignored); the list is at the top of `deploy/compose.yaml`. The host `.env` is not used by the containers. Other `RAG_` settings go under `app.environment` in the compose file.

## Models without downloading them

The first `up` downloads `qwen2.5:7b` and `nomic-embed-text` (about 5 GB). If the machine already has them in an Ollama model folder:

- **Linux host:** set `OLLAMA_MODELS_DIR=<models-dir>` in `deploy/.env`; the container uses the folder directly.
- **Windows host (Docker Desktop):** do not share the folder. Docker Desktop reads Windows folders through a slow bridge: in our test the 7B model loaded for minutes or timed out. Copy the two models into the volume once instead (no internet; about 2.5 minutes for 5 GB):

  ```powershell
  docker compose -f deploy/compose.yaml up --no-start          # creates the volumes
  Get-Content deploy/copy_models.py | docker run --rm -i --user root `
    -v "<models-dir>:/src:ro" -v local-rag_ollama-models:/dst local-rag:latest `
    python - qwen2.5:7b nomic-embed-text
  docker compose -f deploy/compose.yaml up -d                  # ollama-pull finds them and downloads nothing
  ```

## Memory

`qwen2.5:7b` needs about 5.5 GB inside Docker. Docker Desktop on Windows runs a Linux VM that gets half the PC's memory by default. On the 16 GB dev laptop that left Windows with under 1 GB free: the model was paged out and answers took 20-60 s and more, against 9-14 s with Ollama on Windows directly. So:

- 16 GB Windows PC: develop with the normal `uv run` setup; use Docker only to test the install, or set `RAG_CHAT_MODEL=llama3.2:3b` in `deploy/.env`.
- Client deployment: a Linux server (no VM layer) or a machine with 32 GB.

## Security

The API is published on `127.0.0.1` only, and the container Ollama is not published at all. To require API keys, set `RAG_API_KEYS` in `deploy/.env` ([access control](access-control.md)). Before changing the `ports` line to expose the API on a network, set keys and put HTTPS (a reverse proxy) in front.

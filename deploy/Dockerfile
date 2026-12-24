# local-rag API image: the kit with the `api` extra, serving `local-rag serve` on port 8000.
# Build from the repository root:  docker build -f deploy/Dockerfile -t local-rag .
# Normally started through deploy/compose.yaml, which adds Ollama and the volumes.

FROM python:3.12-slim

# uv binary, pinned (Dependabot "docker" updates it); the same tool as development.
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, in their own layer: rebuilt only when pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra api --no-install-project

# Then the kit itself, installed as a package (not editable) so the image needs no source tree.
# README.md and LICENSE are package metadata (pyproject.toml) and ship with the image.
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --extra api --no-editable

# Configuration read at run time; mount your own config/ over it for a client deployment.
COPY config ./config

# Settings for the container (all overridable by RAG_ variables in compose.yaml):
# - project root is /app, so data/ and config/ resolve here;
# - listen on all interfaces inside the container (compose publishes the port on 127.0.0.1 only);
# - Ollama is the "ollama" service of the compose project.
ENV RAG_PROJECT_ROOT=/app \
    RAG_API_HOST=0.0.0.0 \
    RAG_API_PORT=8000 \
    RAG_OLLAMA_BASE_URL=http://ollama:11434

RUN useradd --create-home --uid 10001 rag \
    && mkdir -p /app/data/documents /app/data/chroma /app/data/logs /app/data/users \
    && chown -R rag /app/data
USER rag

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["local-rag", "serve"]

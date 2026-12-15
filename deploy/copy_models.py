"""Copy Ollama models from a host model folder into the Docker model volume, without downloading.

Run inside a container that mounts the host folder at /src (read-only) and the volume at /dst;
see docs/guides/docker.md. Copies each model's manifests, metadata, and blobs, nothing else.

    python copy_models.py qwen2.5:7b nomic-embed-text
"""

import json
import shutil
import sys
import time
from pathlib import Path

SRC, DST = Path("/src"), Path("/dst")
# Ollama has kept manifests in both layouts; copy whichever exist.
MANIFEST_DIRS = ("manifests/registry.ollama.ai", "manifests-v2/ollama.com")


def manifest_name(model: str) -> str:
    """'qwen2.5:7b' -> 'library/qwen2.5/7b'; 'nomic-embed-text' -> 'library/nomic-embed-text/latest'."""
    name, _, tag = model.partition(":")
    return f"{name if '/' in name else 'library/' + name}/{tag or 'latest'}"


def copy_model(model: str) -> set[str]:
    digests: set[str] = set()
    for folder in MANIFEST_DIRS:
        path = SRC / folder / manifest_name(model)
        if not path.is_file():
            continue
        target = DST / folder / manifest_name(model)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        data = json.loads(path.read_text(encoding="utf-8"))
        for layer in [*data.get("layers", []), data.get("config") or {}]:
            if layer.get("digest"):
                digests.add(layer["digest"].replace(":", "-"))
    if not digests:
        sys.exit(f"Model {model} not found in the host folder (no manifest for {manifest_name(model)}).")
    return digests


def main(models: list[str]) -> None:
    if not models:
        sys.exit("Name the models to copy, e.g. qwen2.5:7b nomic-embed-text")
    digests = set().union(*(copy_model(model) for model in models))
    (DST / "blobs").mkdir(parents=True, exist_ok=True)
    (DST / "metadata").mkdir(parents=True, exist_ok=True)
    started, size = time.monotonic(), 0
    for digest in sorted(digests):
        blob = SRC / "blobs" / digest
        shutil.copy2(blob, DST / "blobs" / digest)
        size += blob.stat().st_size
        metadata = SRC / "metadata" / f"{digest}.json"
        if metadata.is_file():
            shutil.copy2(metadata, DST / "metadata" / metadata.name)
    print(
        f"Copied {', '.join(models)}: {len(digests)} files, {size / 1e9:.2f} GB in {time.monotonic() - started:.0f} s"
    )


if __name__ == "__main__":
    main(sys.argv[1:])

"""Repository hygiene: committed files must not contain personal machine paths.

Docs and code use placeholders (`<models-dir>`, `<irs-corpus-dir>`) or `RAG_` settings
instead of real folders on someone's computer, so the repository can be shared or moved
to a clean product repository without leaking local details.
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Absolute Windows drive paths (drive letter, colon, slash) and Mac/Linux home folders.
LOCAL_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][A-Za-z0-9_.%-]|(?<![\w.])/(?:Users|home)/[A-Za-z]")
# Generic examples that are nobody's real folder: (file, text on the line).
ALLOWED = {("start-ollama.ps1", "-ModelsDir D:\\models\\ollama")}
SKIP_SUFFIXES = {".pdf", ".docx", ".png", ".jpg", ".lock"}  # binary or generated


def find_local_paths(name: str, text: str) -> list[str]:
    problems = []
    for number, line in enumerate(text.splitlines(), start=1):
        if LOCAL_PATH.search(line) and not any(name == file and example in line for file, example in ALLOWED):
            problems.append(f"{name}:{number}: {line.strip()[:120]}")
    return problems


def test_no_personal_paths_in_committed_files():
    names = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    problems = []
    for name in filter(None, names.split("\0")):
        path = ROOT / name
        if path.suffix.lower() in SKIP_SUFFIXES or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        problems.extend(find_local_paths(name, text))
    assert not problems, (
        "Local machine paths in committed files; use a placeholder such as <models-dir> "
        "or a RAG_ setting instead:\n" + "\n".join(problems)
    )


def test_the_check_recognizes_local_paths():
    # Built from pieces so this file itself contains no local path.
    drive = "C" + ":"
    flagged = [drive + "\\Users\\me\\docs", "see " + drive + "/data/corpus", "/" + "Users/me/rag", "/" + "home/me/rag"]
    fine = ["<models-dir>", "RAG_DOCUMENTS_DIR=data/documents", "https://example.com/a", "ratio 3:1", "%USERPROFILE%"]
    assert all(find_local_paths("x.md", text) for text in flagged)
    assert not any(find_local_paths("x.md", text) for text in fine)

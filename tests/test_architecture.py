"""Architecture guard rail: each part of the package may only import the parts allowed below.

This keeps the pipeline swappable when people or AI assistants change code: a loader that
starts calling a model, or a provider SDK used outside `providers/`, fails this test with
a message saying which rule was broken. Change the tables only on purpose, with a note in
AGENTS.md (pure-Python check because import-linter's compiled part is blocked
by Application Control on the dev machine).
"""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "local_rag"

# Part -> the other parts it may import. A part is a top-level module or subpackage.
ALLOWED: dict[str, set[str]] = {
    "errors": set(),
    "settings": {"errors"},
    "cleaning": set(),
    "loaders": {"errors", "settings", "cleaning"},
    "chunkers": {"errors", "settings"},
    "providers": {"errors", "settings"},
    "indexes": {"errors", "settings"},
    "plugins": {"errors", "settings"},
    "contracts": {"errors", "loaders", "chunkers"},
    "ingestion": {"errors", "settings", "loaders", "chunkers", "providers", "indexes", "plugins"},
    "retrieval": {"errors", "settings", "providers", "indexes"},
    "injection": {"errors", "settings"},
    "generation": {"errors", "settings", "providers", "retrieval", "indexes", "injection"},
    "readiness": {"errors", "settings", "providers", "indexes", "retrieval"},
    "evaluation": {"errors", "settings", "generation", "retrieval", "indexes"},
    "cli": {
        "access",
        "errors",
        "settings",
        "loaders",
        "chunkers",
        "evaluation",
        "generation",
        "indexes",
        "ingestion",
        "retrieval",
        "plugins",
        "querylog",
        "readiness",
        "api",
    },
    "api": {"errors", "settings", "generation", "indexes", "plugins", "querylog", "access", "readiness"},
    "querylog": {"errors", "settings"},
    "access": {"errors", "settings"},
    "__main__": {"cli"},
    "__init__": {"*"},  # the public API re-exports everything
}
# Vendor SDKs: only providers/ may use them, so swapping a vendor touches one place.
VENDOR_PACKAGES = {"langchain_ollama", "langchain_chroma", "chromadb", "ollama", "fastembed"}
VENDOR_EXCEPTIONS = {("cli", "ollama"), ("api", "ollama")}  # both map Ollama's ResponseError to a message


def _part(path: Path) -> str:
    relative = path.relative_to(PACKAGE)
    return relative.parts[0] if len(relative.parts) > 1 else relative.stem


def _imports(path: Path) -> list[tuple[str, int, str]]:
    """(kind, line, target) for every import in the file, including lazy ones in functions."""
    relative = path.relative_to(PACKAGE).with_suffix("")
    package_parts = list(relative.parts[:-1])  # the package this module lives in, below local_rag
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level > 0:
            base = package_parts[: len(package_parts) - (node.level - 1)]
            target = base + (node.module.split(".") if node.module else [])
            names = [alias.name for alias in node.names] if not target else [target[0]]
            for name in names:  # "from . import x" inside a top-level module imports part x
                found.append(("internal", node.lineno, name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(("absolute", node.lineno, node.module))
        elif isinstance(node, ast.Import):
            found.extend(("absolute", node.lineno, alias.name) for alias in node.names)
    return found


def _modules() -> list[Path]:
    return sorted(path for path in PACKAGE.rglob("*.py") if "__pycache__" not in path.parts)


def test_every_part_has_a_rule():
    parts = {_part(path) for path in _modules()}
    assert parts <= set(ALLOWED), f"New part(s) without an import rule: {sorted(parts - set(ALLOWED))}"


def test_parts_import_only_what_they_are_allowed_to():
    problems = []
    for path in _modules():
        part = _part(path)
        allowed = ALLOWED.get(part, set())
        for kind, line, target in _imports(path):
            top = target.split(".")[0]
            where = f"{path.relative_to(PACKAGE).as_posix()}:{line}"
            if kind == "absolute" and top == "local_rag":
                problems.append(f"{where} imports the public API `local_rag`; use a relative import of the part")
            elif kind == "internal" and top != part and "*" not in allowed and top not in allowed:
                problems.append(f"{where}: `{part}` may not import `{top}` (allowed: {sorted(allowed) or 'nothing'})")
            elif kind == "absolute" and top in VENDOR_PACKAGES and part != "providers":
                if (part, top) not in VENDOR_EXCEPTIONS:
                    problems.append(f"{where}: vendor package `{top}` may only be used in providers/")
    assert not problems, "Architecture rules broken:\n" + "\n".join(problems)


def test_the_check_catches_a_forbidden_import(tmp_path: Path, monkeypatch):
    """The guard rail itself must work: a loader importing a provider is reported."""
    package = tmp_path / "local_rag"
    (package / "loaders").mkdir(parents=True)
    (package / "loaders" / "bad.py").write_text("from ..providers import get_chat_model\n", encoding="utf-8")
    monkeypatch.setattr(__import__(__name__, fromlist=["PACKAGE"]), "PACKAGE", package)
    try:
        test_parts_import_only_what_they_are_allowed_to()
    except AssertionError as error:
        assert "`loaders` may not import `providers`" in str(error)
    else:
        raise AssertionError("forbidden import was not reported")

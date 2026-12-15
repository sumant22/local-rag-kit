"""Access control, level 1: API keys map to roles, and each role may retrieve only matching chunks.

Roles are defined in the access file (RAG_ACCESS_FILE, default config/access.toml), each as
metadata filters, for example `department = ["hr", "all"]`: a chunk is visible to the role
when every key matches one of the listed values. A chunk without that metadata key matches
nothing, so unlabelled documents stay hidden (default deny). A role that may see everything
says so explicitly with `all_documents = true`.

Keys come only from RAG_API_KEYS ("role:key" pairs, comma-separated), never from a file in
the repository. The role's filters are combined with the caller's own filters before
retrieval, so a caller can narrow the search but never widen it.
"""

import hmac
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .errors import AccessDeniedError, LocalRagError
from .settings import get_settings

FilterValue = str | int | float | bool
# Shorter keys are easy to guess. Generate keys with, for example:
#   python -c "import secrets; print(secrets.token_urlsafe(32))"
MIN_KEY_LENGTH = 20


@dataclass(frozen=True)
class Role:
    name: str
    # Metadata key -> allowed values; empty only when all_documents is true.
    filters: dict[str, list[FilterValue]] = field(default_factory=dict)
    all_documents: bool = False


def load_roles(path: Path | None = None) -> dict[str, Role]:
    """Read and validate the roles in the access file."""
    path = get_settings().access_file if path is None else path
    if not path.is_file():
        raise LocalRagError(f"Access file not found: {path}. Check RAG_ACCESS_FILE.")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as error:
        raise LocalRagError(f"Could not parse access file {path}: {error}") from error
    raw_roles = data.get("roles")
    if not isinstance(raw_roles, dict) or not raw_roles:
        raise LocalRagError(f"{path} defines no roles; add at least one [roles.<name>] table.")
    return {name: _role(name, raw, path) for name, raw in raw_roles.items()}


def _role(name: str, raw: object, path: Path) -> Role:
    where = f"{path}, role '{name}'"
    if not isinstance(raw, dict):
        raise LocalRagError(f"{where}: must be a table.")
    unknown = sorted(set(raw) - {"filters", "all_documents", "description"})
    if unknown:
        allowed = "filters, all_documents, description"
        raise LocalRagError(f"{where}: unknown keys {', '.join(unknown)} (allowed: {allowed}).")
    all_documents = raw.get("all_documents", False)
    if not isinstance(all_documents, bool):
        raise LocalRagError(f"{where}: all_documents must be true or false.")
    raw_filters = raw.get("filters", {})
    if not isinstance(raw_filters, dict):
        raise LocalRagError(f'{where}: filters must be a table, e.g. filters = {{ department = ["hr"] }}.')
    filters: dict[str, list[FilterValue]] = {}
    for key, value in raw_filters.items():
        values = value if isinstance(value, list) else [value]
        if not values or not all(isinstance(item, str | int | float | bool) for item in values):
            raise LocalRagError(f"{where}: filter '{key}' needs one or more text, number, or true/false values.")
        filters[key] = values
    if all_documents and filters:
        raise LocalRagError(f"{where}: use either all_documents = true or filters, not both.")
    if not all_documents and not filters:
        # An empty filter table would otherwise mean "everything": make that a deliberate choice.
        raise LocalRagError(f"{where}: grants nothing; add filters, or all_documents = true for full access.")
    return Role(name=name, filters=filters, all_documents=all_documents)


def load_api_keys(roles: dict[str, Role]) -> dict[str, Role]:
    """Key -> role from RAG_API_KEYS; empty when no keys are configured (the API is then open)."""
    raw = get_settings().api_keys.get_secret_value()
    keys: dict[str, Role] = {}
    for position, pair in enumerate(item.strip() for item in raw.split(",") if item.strip()):
        # Messages name the position, never the key itself.
        name, sep, key = pair.partition(":")
        name, key = name.strip(), key.strip()
        if not sep or not name or not key:
            raise LocalRagError(f"RAG_API_KEYS entry {position + 1} must look like role:key.")
        if name not in roles:
            known = ", ".join(sorted(roles))
            raise LocalRagError(f"RAG_API_KEYS entry {position + 1} names unknown role '{name}' (roles: {known}).")
        if len(key) < MIN_KEY_LENGTH:
            raise LocalRagError(f"RAG_API_KEYS entry {position + 1}: keys need at least {MIN_KEY_LENGTH} characters.")
        if key in keys:
            raise LocalRagError(f"RAG_API_KEYS entry {position + 1} repeats an earlier key.")
        keys[key] = roles[name]
    return keys


def role_for_key(key: str | None, keys: dict[str, Role]) -> Role | None:
    """The role of a presented key, or None; compares in constant time so timing reveals nothing."""
    if not key:
        return None
    found = None
    for known, role in keys.items():
        if hmac.compare_digest(known.encode("utf-8"), key.encode("utf-8")):
            found = role
    return found


def restrict_filters(filters: dict | None, role: Role) -> dict:
    """The caller's filters narrowed to what the role may see.

    For a key the role restricts, the caller's values are kept only if the role allows them;
    if none are left the request asks for documents outside the role and is refused.
    """
    combined = dict(filters or {})
    for key, allowed in role.filters.items():
        if key not in combined:
            combined[key] = list(allowed)
            continue
        wanted = combined[key] if isinstance(combined[key], list) else [combined[key]]
        kept = [value for value in wanted if value in allowed]
        if not kept:
            raise AccessDeniedError(f"Your role ('{role.name}') does not allow the filter {key}={wanted}.")
        combined[key] = kept
    return combined

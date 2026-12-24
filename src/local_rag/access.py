"""Access control, level 1: API keys map to roles, and each role may retrieve only matching chunks.

Roles are defined in the access file (RAG_ACCESS_FILE, default config/access.toml), each as
metadata filters, for example `department = ["hr", "all"]`: a chunk is visible to the role
when every key matches one of the listed values. A chunk without that metadata key matches
nothing, so unlabelled documents stay hidden (default deny). A role that may see everything
says so explicitly with `all_documents = true`.

Keys come from two places, never from a file in the repository:

- RAG_API_KEYS: shared role keys, "role:key" pairs, comma-separated; the log shows only the role.
- The users file (RAG_API_USERS_FILE, git-ignored): one key per person with a name and a role,
  stored only as a SHA-256 hash and managed with `local-rag keys add/list/revoke`. The server
  rereads the file when it changes, so a revoked key stops working without a restart.

The role's filters are combined with the caller's own filters before retrieval, so a caller
can narrow the search but never widen it.
"""

import hashlib
import hmac
import logging
import os
import re
import secrets
import threading
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .errors import AccessDeniedError, LocalRagError
from .settings import get_settings

FilterValue = str | int | float | bool
# Shorter keys are easy to guess. Generate keys with, for example:
#   python -c "import secrets; print(secrets.token_urlsafe(32))"
MIN_KEY_LENGTH = 20
# Names appear in logs and messages: letters, digits, and . _ @ - (an e-mail address fits).
USER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,63}")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
USERS_FILE_HEADER = """\
# API users of local-rag (RAG_API_USERS_FILE). Manage with `local-rag keys add/list/revoke`.
# Only a SHA-256 hash of each key is stored; the key itself is shown once, when the user is added.
# Keep this file out of Git; who sees which documents is set by the role (config/access.toml).
"""

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Role:
    name: str
    # Metadata key -> allowed values; empty only when all_documents is true.
    filters: dict[str, list[FilterValue]] = field(default_factory=dict)
    all_documents: bool = False


@dataclass(frozen=True)
class Caller:
    """Who sent a request: their role, and their name when the key is a personal one."""

    role: Role
    user: str | None = None  # None for a shared role key from RAG_API_KEYS


@dataclass(frozen=True)
class ApiUser:
    name: str
    role: str
    key_sha256: str
    created: str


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


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def load_users(path: Path | None = None) -> dict[str, ApiUser]:
    """Read and check the users file; empty when it does not exist. Roles are checked by the caller."""
    path = get_settings().api_users_file if path is None else path
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as error:
        raise LocalRagError(f"Could not parse users file {path}: {error}") from error
    raw_users = data.get("users", {})
    if not isinstance(raw_users, dict):
        raise LocalRagError(f"{path}: [users] must hold one table per user.")
    users: dict[str, ApiUser] = {}
    seen_hashes: set[str] = set()
    for name, raw in raw_users.items():
        where = f"{path}, user '{name}'"
        if not USER_NAME.fullmatch(name):
            raise LocalRagError(f"{where}: names may use letters, digits, and . _ @ - (at most 64).")
        if not isinstance(raw, dict) or not isinstance(raw.get("role"), str):
            raise LocalRagError(f'{where}: needs role = "<role name>".')
        digest = raw.get("key_sha256")
        if not isinstance(digest, str) or not SHA256_HEX.fullmatch(digest):
            raise LocalRagError(f"{where}: key_sha256 must be 64 lowercase hex characters (use `local-rag keys add`).")
        if digest in seen_hashes:
            raise LocalRagError(f"{where}: has the same key as an earlier user.")
        seen_hashes.add(digest)
        users[name] = ApiUser(name, raw["role"], digest, str(raw.get("created", "")))
    return users


def save_users(users: dict[str, ApiUser], path: Path | None = None) -> None:
    """Write the users file in one step, so the server never reads half of it."""
    path = get_settings().api_users_file if path is None else path
    lines = [USERS_FILE_HEADER]
    for user in sorted(users.values(), key=lambda user: user.name):
        # Names and roles are checked (letters, digits, . _ @ -), so plain quoting is valid TOML.
        lines.append(
            f'\n[users."{user.name}"]\nrole = "{user.role}"\nkey_sha256 = "{user.key_sha256}"\n'
            f'created = "{user.created}"\n'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(lines), encoding="utf-8", newline="\n")
    os.chmod(temporary, 0o600)  # owner only where the system supports it (not on Windows)
    os.replace(temporary, path)


def add_user(name: str, role: str) -> str:
    """Add a user with a new random key and return the key; only its hash is stored."""
    if not USER_NAME.fullmatch(name):
        raise LocalRagError(f"User name '{name}': use letters, digits, and . _ @ - (at most 64).")
    roles = load_roles()
    if role not in roles:
        raise LocalRagError(f"Unknown role '{role}' (roles: {', '.join(sorted(roles))}).")
    users = load_users()
    if name in users:
        raise LocalRagError(f"User '{name}' already exists. To give them a new key: keys revoke {name}, then add.")
    key = secrets.token_urlsafe(32)
    users[name] = ApiUser(name, role, hash_key(key), datetime.now(UTC).date().isoformat())
    save_users(users)
    return key


def revoke_user(name: str) -> None:
    users = load_users()
    if name not in users:
        raise LocalRagError(f"No user '{name}' in {get_settings().api_users_file}.")
    del users[name]
    save_users(users)


class Credentials:
    """Who a presented key belongs to: shared role keys plus the users file, reread when it changes.

    A users file that becomes invalid while the server runs is not half-applied: no personal
    key is accepted until it is fixed (shared keys keep working), and the API stays closed.
    """

    def __init__(self, roles: dict[str, Role] | None, shared_keys: dict[str, Role], users_file: Path) -> None:
        # None: not read yet (an open API needs no access file); read when the first user appears.
        self.roles = roles
        self.shared_keys = shared_keys
        self.users_file = users_file
        self._lock = threading.Lock()
        self._stamp: tuple[int, int] | None = None
        self._by_hash: dict[str, Caller] = {}
        self._broken = False
        self._refresh(strict=True)

    @property
    def is_open(self) -> bool:
        """True when no key of either kind exists: the API then answers everyone."""
        self._refresh()
        return not self.shared_keys and not self._by_hash and not self._broken

    def caller(self, key: str | None) -> Caller | None:
        """The caller a key belongs to, or None. Every comparison runs, so timing reveals nothing."""
        if not key:
            return None
        self._refresh()
        role = role_for_key(key, self.shared_keys)
        digest = hash_key(key).encode("ascii")
        found = Caller(role) if role else None
        for known, caller in self._by_hash.items():
            if hmac.compare_digest(known.encode("ascii"), digest):
                found = caller
        return found

    def _refresh(self, strict: bool = False) -> None:
        stamp = _file_stamp(self.users_file)
        if stamp == self._stamp:
            return
        with self._lock:
            if stamp == self._stamp:
                return
            try:
                by_hash = {}
                users = load_users(self.users_file)
                if users and self.roles is None:
                    self.roles = load_roles()
                for user in users.values():
                    if user.role not in self.roles:
                        known = ", ".join(sorted(self.roles)) or "none loaded"
                        raise LocalRagError(
                            f"{self.users_file}: user '{user.name}' has unknown role '{user.role}' (roles: {known})."
                        )
                    by_hash[user.key_sha256] = Caller(self.roles[user.role], user.name)
            except LocalRagError as error:
                if strict:
                    raise
                logger.error("API users file not applied; no personal key is accepted until it is fixed: %s", error)
                self._by_hash, self._broken = {}, True
            else:
                if self._stamp is not None or strict:
                    logger.info("API users loaded from %s: %d user(s).", self.users_file, len(by_hash))
                self._by_hash, self._broken = by_hash, False
            self._stamp = stamp


def _file_stamp(path: Path) -> tuple[int, int] | None:
    """Modification time and size; a change in either means the file was rewritten."""
    try:
        status = path.stat()
    except OSError:
        return None
    return status.st_mtime_ns, status.st_size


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

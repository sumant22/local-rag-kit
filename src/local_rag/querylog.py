"""Query log: one JSON line per answered question, plus feedback lines that point back to it.

What is stored is set by RAG_QUERY_LOG:

    off       nothing
    metadata  (default) when, which API role and user (personal keys only), index, k, filters,
              retrieved chunk IDs, cited sources, abstained, latency, the kind of failure of a
              question that got no answer (`error`), and the rating of feedback; no question,
              answer, or comment text. A user name is personal data: plan the log's retention.
    full      metadata plus the question, the answer, and feedback comments

The file is RAG_QUERY_LOG_FILE (default data/logs/queries.jsonl), appended to and never
rewritten, so it can be read with any JSON-lines tool while the server runs. Rotation and
retention are left to the deployment.
"""

import json
import logging
import threading
import uuid
from datetime import UTC, datetime
from typing import Literal

from .errors import LocalRagError
from .settings import get_settings

Rating = Literal["up", "down"]

logger = logging.getLogger(__name__)
# The API answers in worker threads; one writer at a time keeps lines whole.
_write_lock = threading.Lock()


def log_query(
    *,
    interface: str,
    role: str | None = None,
    user: str | None = None,
    version: str,
    k: int,
    filters: dict | None,
    question: str,
    answer: str,
    abstained: bool,
    retrieved: list[str],
    sources: list[str],
    latency_s: float,
    injection_flags: tuple[str, ...] = (),
) -> str | None:
    """Record one answered question; returns its query ID, or None when logging is off or failed.

    A failed write is reported as a warning and does not fail the answer: the user still
    gets it, and the missing ID tells the caller feedback cannot be recorded.
    """
    mode = get_settings().query_log
    if mode == "off":
        return None
    query_id = uuid.uuid4().hex
    record = {
        "type": "query",
        "id": query_id,
        "time": _now(),
        "interface": interface,
        "role": role,
        "version": version,
        "k": k,
        "filters": filters or {},
        "retrieved": retrieved,
        "sources": sources,
        "abstained": abstained,
        # Only whether the guard found something: the phrases are answer text.
        "injection_flagged": bool(injection_flags),
        "latency_s": round(latency_s, 3),
    }
    if user:  # personal keys only; shared role keys and the CLI have no user name
        record["user"] = user
    if mode == "full":
        record["question"] = question
        record["answer"] = answer
        record["injection_flags"] = list(injection_flags)
    return query_id if _append(record) else None


def log_failure(
    *,
    interface: str,
    role: str | None = None,
    user: str | None = None,
    version: str,
    k: int,
    filters: dict | None,
    question: str,
    error: str,
    latency_s: float,
) -> None:
    """Record a question that got no answer, with the kind of failure (e.g. model_timeout).

    Same line type as an answered question, with `error` set, so one reader counts both.
    """
    mode = get_settings().query_log
    if mode == "off":
        return
    record = {
        "type": "query",
        "id": uuid.uuid4().hex,
        "time": _now(),
        "interface": interface,
        "role": role,
        "version": version,
        "k": k,
        "filters": filters or {},
        "error": error,
        "latency_s": round(latency_s, 3),
    }
    if user:  # personal keys only; shared role keys and the CLI have no user name
        record["user"] = user
    if mode == "full":
        record["question"] = question
    _append(record)


def log_feedback(query_id: str, rating: Rating, comment: str | None = None, user: str | None = None) -> None:
    """Record a rating for an earlier query; the comment is kept only in "full" mode."""
    mode = get_settings().query_log
    if mode == "off":
        raise LocalRagError("Query logging is off (RAG_QUERY_LOG=off), so feedback is not recorded.")
    record = {"type": "feedback", "query_id": query_id, "time": _now(), "rating": rating}
    if user:  # personal keys only; shared role keys and the CLI have no user name
        record["user"] = user
    if mode == "full" and comment:
        record["comment"] = comment
    if not _append(record):
        raise LocalRagError("The feedback could not be written to the query log; see the server log.")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _append(record: dict) -> bool:
    path = get_settings().query_log_file
    line = json.dumps(record, ensure_ascii=False) + "\n"
    try:
        with _write_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                file.write(line)
    except OSError as error:
        logger.warning("Query log not written to %s: %s", path, error)
        return False
    return True

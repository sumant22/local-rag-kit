"""Query pipeline, answer half: answer a question from retrieved chunks only.

The wording sent to the model comes from a prompt set: a folder with `system.md`,
`user.md`, and `prompt.toml` (see `prompts/default/`). Each index profile names its
prompt set; client prompt sets in RAG_PROMPTS_DIR are found before the built-in ones,
so a client changes wording without changing code.
"""

import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from .errors import InputLimitError, LocalRagError
from .indexes import NAME, get_index
from .injection import check_answer, remove_phrases, strip_instructions
from .providers import get_chat_model
from .retrieval import Filters, retrieve_documents
from .settings import get_settings

BUILT_IN_PROMPTS = Path(__file__).parent / "prompts"
PROMPT_FILES = ("system.md", "user.md", "prompt.toml")
_PROMPT_KEYS = {"abstain_message", "abstain_marker"}
# Only these placeholders are replaced, so other braces in a prompt are sent as written.
_REQUIRED_USER_PLACEHOLDERS = ("{question}", "{context}")


@dataclass(frozen=True)
class Prompt:
    name: str
    folder: Path
    system: str  # template; may contain {abstain_message}
    user: str  # template; contains {question} and {context}
    abstain_message: str
    abstain_marker: str

    @property
    def hash(self) -> str:
        """Short fingerprint of the wording, recorded with evaluation results."""
        parts = (self.system, self.user, self.abstain_message, self.abstain_marker)
        return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:12]

    def system_message(self) -> str:
        return self.system.replace("{abstain_message}", self.abstain_message)

    def user_message(self, question: str, context: str) -> str:
        return self.user.replace("{question}", question).replace("{context}", context)


def _read_text(path: Path) -> str:
    # Line endings normalized: Git may check prompt files out with CRLF on Windows,
    # which would otherwise change the text sent to the model.
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    return text.rstrip("\n")


def _prompt_folders() -> list[Path]:
    client = get_settings().prompts_dir
    return ([client] if client is not None else []) + [BUILT_IN_PROMPTS]


def available_prompts() -> list[str]:
    names = {path.name for folder in _prompt_folders() if folder.is_dir() for path in folder.iterdir() if path.is_dir()}
    return sorted(names)


def load_prompt(name: str = "default") -> Prompt:
    """Load a prompt set by name: RAG_PROMPTS_DIR first, then the built-in prompts."""
    if not NAME.fullmatch(name):
        raise LocalRagError(f"Prompt name '{name}' may contain letters, digits, '_' and '-'.")
    folder = next((base / name for base in _prompt_folders() if (base / name).is_dir()), None)
    if folder is None:
        raise LocalRagError(f"Prompt '{name}' not found. Available: {', '.join(available_prompts())}.")
    missing = [file for file in PROMPT_FILES if not (folder / file).is_file()]
    if missing:
        raise LocalRagError(f"Prompt folder {folder} is missing {', '.join(missing)}.")
    try:
        settings = tomllib.loads(_read_text(folder / "prompt.toml"))
    except tomllib.TOMLDecodeError as error:
        raise LocalRagError(f"Could not parse {folder / 'prompt.toml'}: {error}") from error
    unknown = sorted(set(settings) - _PROMPT_KEYS)
    if unknown:
        raise LocalRagError(f"{folder / 'prompt.toml'}: unknown key(s) {', '.join(unknown)}.")
    abstain_message = settings.get("abstain_message")
    if not isinstance(abstain_message, str) or not abstain_message.strip():
        raise LocalRagError(f"{folder / 'prompt.toml'}: 'abstain_message' must be non-empty text.")
    abstain_marker = settings.get("abstain_marker", abstain_message)
    if not isinstance(abstain_marker, str) or not abstain_marker.strip():
        raise LocalRagError(f"{folder / 'prompt.toml'}: 'abstain_marker' must be non-empty text.")
    user = _read_text(folder / "user.md")
    absent = [placeholder for placeholder in _REQUIRED_USER_PLACEHOLDERS if placeholder not in user]
    if absent:
        raise LocalRagError(f"{folder / 'user.md'} must contain {' and '.join(absent)}.")
    return Prompt(
        name=name,
        folder=folder,
        system=_read_text(folder / "system.md"),
        user=user,
        abstain_message=abstain_message.strip(),
        abstain_marker=abstain_marker.strip().lower(),
    )


def is_abstention(answer: str, prompt: Prompt | None = None) -> bool:
    prompt = load_prompt() if prompt is None else prompt
    return prompt.abstain_marker in answer.lower()


def format_context(documents: list[Document]) -> str:
    context_parts = []
    for document in documents:
        page = document.metadata.get("page")
        page_label = f", page: {page}" if page is not None else ""
        context_parts.append(
            f"[source: {document.metadata['source']}{page_label}, "
            f"chunk: {int(document.metadata['chunk']) + 1}]\n{document.page_content}"
        )
    return "\n\n".join(context_parts)


def generate_answer(question: str, documents: list[Document], prompt: Prompt | None = None) -> str:
    """Ask the chat model to answer `question` from the given excerpts only."""
    prompt = load_prompt() if prompt is None else prompt
    response = get_chat_model().invoke(
        [
            SystemMessage(content=prompt.system_message()),
            HumanMessage(content=prompt.user_message(question, format_context(documents))),
        ]
    )
    return str(response.content).strip()


def source_names(documents: list[Document]) -> list[str]:
    return sorted({str(document.metadata["source"]) for document in documents})


@dataclass(frozen=True)
class Citation:
    """One passage given to the answer model: where it is in the documents."""

    number: int
    source: str
    page: int | None = None
    section: str | None = None

    def label(self) -> str:
        """E.g. 'p530.pdf, page 12, section "Mortgage Credit Certificates"'."""
        parts = [self.source]
        if self.page is not None:
            parts.append(f"page {self.page}")
        if self.section:
            parts.append(f'section "{self.section}"')
        return ", ".join(parts)


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]
    # True when the model replied that the passages do not contain the answer; the
    # citations are then the passages searched, not evidence for the text.
    abstained: bool
    # The retrieved chunks given to the model, best first (store IDs), for the query log.
    chunk_ids: list[str] = field(default_factory=list)
    # Answer text that came only from a passage addressed to the model (RAG_INJECTION_GUARD);
    # empty when nothing was found or the guard is off.
    injection_flags: tuple[str, ...] = ()

    @property
    def sources(self) -> list[str]:
        return sorted({citation.source for citation in self.citations})


def cite(documents: list[Document]) -> list[Citation]:
    """Citations for the passages, best first; chunks from the same page and section are cited once."""
    citations: list[Citation] = []
    seen: set[tuple] = set()
    for document in documents:
        metadata = document.metadata
        page = int(metadata["page"]) if metadata.get("page") is not None else None
        section = str(metadata["section"]) if metadata.get("section") else None
        key = (str(metadata["source"]), page, section)
        if key not in seen:
            seen.add(key)
            citations.append(Citation(len(citations) + 1, *key))
    return citations


def answer_with_citations(
    question: str,
    version: str | None = None,
    k: int | None = None,
    filters: Filters = None,
) -> Answer:
    """Answer from the best k passages and cite each passage (source, page, section)."""
    settings = get_settings()
    k = settings.answer_k if k is None else k
    if k < 1:
        raise ValueError("k must be at least 1.")
    check_input_limits(question, k)
    prompt = load_prompt(get_index(version).prompt)
    documents = retrieve_documents(question, k=k, version=version, filters=filters)
    text, flags = guarded_answer(question, documents, prompt)
    return Answer(
        text=text,
        citations=cite(documents),
        abstained=is_abstention(text, prompt),
        chunk_ids=[_chunk_id(document) for document in documents],
        injection_flags=flags,
    )


def check_input_limits(question: str, k: int) -> None:
    """Refuse a question or k above the configured limits, before any retrieval or model call."""
    settings = get_settings()
    if len(question) > settings.max_question_chars:
        raise InputLimitError(
            f"The question is {len(question):,} characters; the limit is {settings.max_question_chars:,} "
            "(RAG_MAX_QUESTION_CHARS)."
        )
    if k > settings.max_answer_k:
        raise InputLimitError(f"k is {k}; at most {settings.max_answer_k} passages can be sent (RAG_MAX_ANSWER_K).")


def guarded_answer(
    question: str, documents: list[Document], prompt: Prompt | None = None
) -> tuple[str, tuple[str, ...]]:
    """Answer with the prompt-injection guard of RAG_INJECTION_GUARD; returns (text, flagged phrases).

    The check always looks at the chunks as retrieved, also when "strip" hid passages from
    the model, so a finding means the answer carries text from an instruction passage.
    """
    guard = get_settings().injection_guard
    if guard == "off":
        return generate_answer(question, documents, prompt), ()
    sent = strip_instructions(documents) if guard == "strip" else documents
    text = generate_answer(question, sent, prompt)
    finding = check_answer(text, documents)
    if finding and guard in ("remove", "strip"):
        text = remove_phrases(text, finding)
    return text, finding.phrases


def _chunk_id(document: Document) -> str:
    """The stored ID; source#chunk when the store gave none (an older store or a test double)."""
    return document.id or f"{document.metadata.get('source')}#{document.metadata.get('chunk')}"


def answer_question(
    question: str,
    version: str | None = None,
    k: int | None = None,
    filters: Filters = None,
) -> tuple[str, list[str]]:
    """The answer text and the source file names; `answer_with_citations` gives pages and sections too."""
    answer = answer_with_citations(question, version=version, k=k, filters=filters)
    return answer.text, answer.sources

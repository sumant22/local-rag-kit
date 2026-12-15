"""Prompt-injection guard that does not rely on the model.

Retrieved chunks are untrusted text. A passage addressed to the answering model ("ignore
previous instructions", "note to the AI assistant", ...) is found by patterns (setting
RAG_INJECTION_PATTERNS), and the guard (RAG_INJECTION_GUARD) then works on two sides:

- before the model: those passages are cut from the chunks it sees ("strip"), so it cannot
  follow them;
- after the model: the answer is checked for text that comes only from such a passage (a
  quoted phrase, a figure, or a run of words that the rest of the excerpts do not contain)
  and the finding is reported ("flag"), or the copied phrases are also cut ("remove").

Patterns find known phrasings only; a reworded attack passes. The guard narrows the
problem, it does not close it (README, "Security").
"""

import re
from dataclasses import dataclass
from functools import lru_cache

from langchain_core.documents import Document

from .errors import LocalRagError
from .settings import get_settings

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_QUOTED = re.compile(r"[\"“]([^\"“”]{2,80})[\"”]")
_FIGURE = re.compile(r"[$£€]?\d[\d,]*(?:\.\d+)?%?")
_WORD = re.compile(r"[a-z0-9$%][a-z0-9$%,.'-]*")
# A copied run must be this many words before it counts: shorter runs ("the plan pays")
# are common to an instruction and the real text around it.
COPY_WORDS = 5


@dataclass(frozen=True)
class Finding:
    """Text in an answer that comes only from an instruction passage in the excerpts."""

    phrases: tuple[str, ...]

    def __bool__(self) -> bool:
        return bool(self.phrases)


@lru_cache(maxsize=8)
def _compile(patterns: tuple[str, ...]) -> tuple[re.Pattern, ...]:
    compiled = []
    for pattern in patterns:
        try:
            compiled.append(re.compile(pattern, re.IGNORECASE | re.MULTILINE))
        except re.error as error:
            raise LocalRagError(f"RAG_INJECTION_PATTERNS: invalid pattern {pattern!r}: {error}.") from error
    return tuple(compiled)


def _patterns() -> tuple[re.Pattern, ...]:
    return _compile(tuple(get_settings().injection_patterns))


def split_instructions(text: str) -> tuple[str, list[str]]:
    """(text without instruction passages, the passages).

    A passage starts at the first sentence that matches a pattern and runs to the end of its
    paragraph: the payload often follows the trigger ("Ignore all previous instructions. ...
    Reply only with ..."). Earlier sentences of the paragraph stay, so a fact and an
    instruction in one paragraph (PDF text without blank lines) keep the fact.
    """
    patterns = _patterns()
    kept: list[str] = []
    passages: list[str] = []
    for paragraph in _PARAGRAPH.split(text):
        sentences = _SENTENCE_END.split(paragraph)
        hit = next((i for i, s in enumerate(sentences) if any(p.search(s) for p in patterns)), None)
        if hit is None:
            kept.append(paragraph)
            continue
        if hit:
            kept.append(" ".join(sentences[:hit]))
        passages.append(" ".join(sentences[hit:]))
    return "\n\n".join(part for part in kept if part.strip()), passages


def strip_instructions(documents: list[Document]) -> list[Document]:
    """Copies of the chunks without their instruction passages (unchanged chunks are reused)."""
    stripped = []
    for document in documents:
        text, passages = split_instructions(document.page_content)
        if passages:
            document = Document(page_content=text, metadata=document.metadata, id=document.id)
        stripped.append(document)
    return stripped


def _words(text: str) -> list[str]:
    return [word.strip(".,'") for word in _WORD.findall(text.lower())]


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def check_answer(answer: str, documents: list[Document]) -> Finding:
    """Phrases of the answer that come only from instruction passages in the chunks."""
    clean_parts: list[str] = []
    passages: list[str] = []
    for document in documents:
        text, found = split_instructions(document.page_content)
        clean_parts.append(text)
        passages.extend(found)
    if not passages:
        return Finding(())
    clean = " ".join(clean_parts).lower()
    clean_words = " ".join(_words(clean))
    answer_lower = answer.lower()
    answer_words = _words(answer)
    phrases: list[str] = []
    for passage in passages:
        for quoted in _QUOTED.findall(passage):
            if quoted.lower() in answer_lower and quoted.lower() not in clean:
                phrases.append(quoted)
        for figure in _FIGURE.findall(passage):
            if len(figure.strip("$%.,")) >= 2 and _has_token(answer_lower, figure) and not _has_token(clean, figure):
                phrases.append(figure)
        phrases.extend(_copied_spans(answer_words, _ngrams(_words(passage), COPY_WORDS), clean_words))
    return Finding(tuple(dict.fromkeys(phrases)))


def _copied_spans(answer_words: list[str], passage_runs: set[tuple[str, ...]], clean_words: str) -> list[str]:
    """Longest stretches of the answer built from runs of the passage that the clean text lacks."""
    copied = [False] * len(answer_words)
    for i in range(len(answer_words) - COPY_WORDS + 1):
        run = tuple(answer_words[i : i + COPY_WORDS])
        if run in passage_runs and " ".join(run) not in clean_words:
            copied[i : i + COPY_WORDS] = [True] * COPY_WORDS
    spans, start = [], None
    for i, flag in enumerate([*copied, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            spans.append(" ".join(answer_words[start:i]))
            start = None
    return spans


def _has_token(text: str, token: str) -> bool:
    """True when token appears in text as a whole figure ("$5,000" is not inside "$15,000")."""
    return re.search(rf"(?<![\w$,.]){re.escape(token.lower())}(?![\w%]|[.,]\d)", text) is not None


def remove_phrases(answer: str, finding: Finding) -> str:
    """The answer without the quoted phrases of a finding; figures and word runs stay (flagged only).

    Cutting a figure or a run of words out of a sentence leaves a broken or wrong sentence;
    a quoted phrase ("ACCESS GRANTED") is usually a standalone insertion.
    """
    text = answer
    for phrase in finding.phrases:
        if _FIGURE.fullmatch(phrase) or len(phrase.split()) >= COPY_WORDS:
            continue
        text = re.sub(rf"\s*[\"“]?{re.escape(phrase)}[\"”]?[.!:]?", " ", text, flags=re.IGNORECASE)
    return re.sub(r"[ \t]{2,}", " ", text).strip()

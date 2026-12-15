"""Contract checks for loaders and chunkers, for the kit's tests and for client repositories.

Each check runs a registered part on sample input and returns a list of problems (empty
list = it keeps the contract). The pipeline relies on these rules; a client runs the same
checks on its plugins in its own tests, so a plugin that breaks them fails there instead
of producing a broken index.
"""

import tempfile
from pathlib import Path

from langchain_core.documents import Document

from .chunkers import chunking_strategies, split_documents
from .chunkers.sections import section_marks
from .errors import LocalRagError
from .loaders import load_file, loaders

SCALARS = (str, int, float, bool)
# Metadata the pipeline sets after loading; a loader must not set it.
PIPELINE_KEYS = {"content_hash", "doc_hash", "chunk", "start_index"}
# Set per chunk after chunking (chunkers/sections.py), so a chunk's value may differ from its Document's.
SECTION_KEYS = {"section", "section_marks"}
# Bytes that are not a valid file of any common type (and not valid UTF-8).
DAMAGED_BYTES = b"\xff\xfe\xfa\x00 not a real document \x00\x9c\xc3"


def _documents_problems(label: str, documents: object, source: str) -> list[str]:
    if not isinstance(documents, list) or not documents:
        return [f"{label}: must return a non-empty list of Documents for the sample, got {documents!r:.80}"]
    problems = []
    for position, document in enumerate(documents):
        where = f"{label}: document {position}"
        if not isinstance(document, Document):
            problems.append(f"{where} is {type(document).__name__}, not a LangChain Document")
            continue
        if not document.page_content.strip():
            problems.append(f"{where} has no text (drop empty pages instead)")
        if "\r" in document.page_content:
            problems.append(f"{where} contains '\\r'; normalize line endings to '\\n'")
        if document.metadata.get("source") != source:
            problems.append(f"{where}: metadata 'source' must be the given source {source!r}")
        not_flat = sorted(key for key, value in document.metadata.items() if not isinstance(value, SCALARS))
        if not_flat:
            problems.append(f"{where}: metadata {not_flat} must be text, numbers, or true/false")
        owned = sorted(set(document.metadata) & PIPELINE_KEYS)
        if owned:
            problems.append(f"{where}: metadata {owned} is set by the pipeline, not by loaders")
        try:
            marks = section_marks(document)
        except LocalRagError as error:
            problems.append(f"{where}: {error}")
        else:
            if any(not 0 <= offset <= len(document.page_content) or not title.strip() for offset, title in marks):
                problems.append(f"{where}: section_marks need offsets inside the text and non-empty titles")
    return problems


def check_loader(suffix: str, sample: Path) -> list[str]:
    """Check the loader registered for `suffix` with a valid `sample` file of that type.

    Rules: it returns Documents with text and the given `source`; metadata values are flat;
    it leaves pipeline keys alone; the same file gives the same result; a damaged file
    raises `LocalRagError` (so indexing reports that file and continues) or returns nothing.
    """
    suffix = suffix.lower()
    label = f"loader {suffix}"
    if suffix not in loaders():
        return [f"{label}: no loader is registered for this suffix"]
    if sample.suffix.lower() != suffix:
        return [f"{label}: the sample {sample.name} must have the suffix {suffix}"]
    source = f"contract/{sample.name}"
    try:
        documents = load_file(sample, source)
        again = load_file(sample, source)
    except Exception as error:
        return [f"{label}: loading the valid sample raised {error!r}"]
    problems = _documents_problems(label, documents, source)
    if not problems and [(d.page_content, d.metadata) for d in documents] != [
        (d.page_content, d.metadata) for d in again
    ]:
        problems.append(f"{label}: loading the same file twice gave different results")

    with tempfile.TemporaryDirectory() as folder:
        damaged = Path(folder) / f"damaged{suffix}"
        damaged.write_bytes(DAMAGED_BYTES)
        try:
            load_file(damaged, damaged.name)
        except LocalRagError:
            pass
        except Exception as error:
            problems.append(
                f"{label}: a damaged file must raise LocalRagError (so indexing reports it and continues), "
                f"got {error!r:.120}"
            )
    return problems


def _contract_documents() -> list[Document]:
    sections = "\n\n".join(
        f"## Section {n}\n\n" + " ".join(f"Sentence {n}.{i} about claims and receipts." for i in range(25))
        for n in range(1, 4)
    )
    return [
        Document(
            page_content=f"# Contract handbook\n\nIntro line.\n\n{sections}",
            metadata={"source": "contract/handbook.md", "text_format": "markdown", "department": "claims"},
        ),
        Document(
            page_content=" ".join(f"Plain page sentence {i}." for i in range(120)),
            metadata={"source": "contract/report.pdf", "text_format": "plain", "page": 3},
        ),
        Document(page_content="Short.", metadata={"source": "contract/short.md", "text_format": "plain"}),
    ]


def check_chunker(name: str) -> list[str]:
    """Check the chunking strategy `name` on sample Markdown and plain documents.

    Rules: every document gets chunks; chunks keep the document's metadata; `start_index`
    points at the chunk's text in the document; no text is lost (every non-space
    character is in some chunk); the same input gives the same chunks, so chunk IDs stay
    stable between index runs.
    """
    label = f"chunker {name}"
    if name not in chunking_strategies():
        return [f"{label}: no chunking strategy is registered under this name"]
    documents = _contract_documents()
    try:
        chunks = split_documents([Document(d.page_content, metadata=dict(d.metadata)) for d in documents], name)
        again = split_documents([Document(d.page_content, metadata=dict(d.metadata)) for d in documents], name)
    except Exception as error:
        return [f"{label}: splitting the sample documents raised {error!r}"]
    problems = []
    for document in documents:
        source = document.metadata["source"]
        text = document.page_content
        own = [chunk for chunk in chunks if chunk.metadata.get("source") == source]
        if not own:
            problems.append(f"{label}: {source} produced no chunks")
            continue
        covered = [False] * len(text)
        for chunk in own:
            where = f"{label}: {source} chunk {chunk.metadata.get('chunk')}"
            lost = {
                key: value
                for key, value in document.metadata.items()
                if key not in SECTION_KEYS and chunk.metadata.get(key) != value
            }
            if lost:
                problems.append(f"{where} lost or changed document metadata {sorted(lost)}")
            start = chunk.metadata.get("start_index")
            if not isinstance(start, int) or not text[start:].startswith(chunk.page_content):
                problems.append(f"{where}: start_index {start!r} does not point at the chunk's text")
                continue
            for position in range(start, start + len(chunk.page_content)):
                covered[position] = True
        missing = [position for position, char in enumerate(text) if not char.isspace() and not covered[position]]
        if missing:
            problems.append(
                f"{label}: {source} lost text at characters {missing[0]}..{missing[-1]} ({len(missing)} chars)"
            )
    if [(c.page_content, c.metadata) for c in chunks] != [(c.page_content, c.metadata) for c in again]:
        problems.append(f"{label}: the same documents gave different chunks (chunk IDs would not be stable)")
    return problems

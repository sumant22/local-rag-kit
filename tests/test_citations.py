"""Citations: section labels on chunks (PDF outline, Markdown headings) and cited passages."""

import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag import Citation, answer_with_citations, check_loader, generation, register_loader, split_documents
from local_rag.errors import LocalRagError
from local_rag.generation import cite
from local_rag.loaders.pdf import page_sections


def test_outline_titles_are_found_in_the_page_text_despite_punctuation():
    texts = [
        "Contents\nWhat's New\nNew limits apply.",
        "Old text continues.\nSelling Your Home\nIf you sell within 9 years ...",
        "More about selling.",
    ]
    entries = [(1, "What's New"), (2, "Selling your home"), (2, "Not on the page")]
    first, second, third = page_sections(texts, entries)
    assert first == (None, [(texts[0].index("What's New"), "What's New")])
    opening, marks = second
    assert opening == "What's New"
    assert marks[0] == (texts[1].index("Selling Your Home"), "Selling your home")
    assert marks[1] == (marks[0][0], "Not on the page")  # not found: placed with the previous title
    assert third == ("Not on the page", [])


def test_every_strategy_labels_chunks_with_the_heading_in_force(configure):
    configure(chunk_size=60, chunk_overlap=0)
    text = "Intro line.\n\n## Trip delays\n\n" + "Delay words. " * 8 + "\n\n## Delayed baggage\n\nTwelve hours."
    document = Document(page_content=text, metadata={"source": "h.md", "text_format": "markdown"})
    for strategy in ("fixed", "markdown_headings", "sections"):
        chunks = split_documents([Document(text, metadata=dict(document.metadata))], strategy)
        sections = {chunk.page_content: chunk.metadata.get("section") for chunk in chunks}
        assert chunks[0].page_content.startswith("Intro line.") and sections[chunks[0].page_content] is None
        assert {s for c, s in sections.items() if "Twelve hours" in c} == {"Delayed baggage"}, strategy
        assert {s for c, s in sections.items() if c.startswith(("Delay words", "words."))} == {"Trip delays"}, strategy


def test_pdf_page_marks_and_opening_section_reach_the_chunks(configure):
    configure(chunk_size=50, chunk_overlap=0)
    text = "Rest of the old section is here in this line.\nNew Part\nFacts of the new part follow."
    marks = json.dumps([[text.index("New Part"), "New Part"]])
    page = Document(text, metadata={"source": "a.pdf", "page": 3, "section": "Old", "section_marks": marks})
    chunks = split_documents([page], "fixed")
    assert [(chunk.page_content[:8], chunk.metadata.get("section")) for chunk in chunks] == [
        ("Rest of ", "Old"),
        ("New Part", "New Part"),
    ]
    assert all("section_marks" not in chunk.metadata for chunk in chunks)  # never stored


def test_malformed_section_marks_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from local_rag import loaders

    monkeypatch.setattr(loaders, "_LOADERS", dict(loaders._LOADERS))

    def bad_loader(path: Path, source: str) -> list[Document]:
        return [Document("Text.", metadata={"source": source, "section_marks": "not json"})]

    register_loader(".badmarks", bad_loader)
    sample = tmp_path / "sample.badmarks"
    sample.write_text("x", encoding="utf-8")
    assert any("section_marks" in problem for problem in check_loader(".badmarks", sample))
    with pytest.raises(LocalRagError, match="section_marks"):
        split_documents(bad_loader(sample, "s.badmarks"), "fixed")


def test_citations_follow_rank_and_cite_a_page_section_once():
    documents = [
        Document("a", metadata={"source": "p530.pdf", "page": 12, "section": "MCCs"}),
        Document("b", metadata={"source": "p530.pdf", "page": 12, "section": "MCCs"}),
        Document("c", metadata={"source": "h.md", "section": "Trip delays"}),
        Document("d", metadata={"source": "notes.md"}),
    ]
    citations = cite(documents)
    assert citations == [
        Citation(1, "p530.pdf", 12, "MCCs"),
        Citation(2, "h.md", None, "Trip delays"),
        Citation(3, "notes.md"),
    ]
    assert citations[0].label() == 'p530.pdf, page 12, section "MCCs"'
    assert citations[2].label() == "notes.md"


@pytest.mark.parametrize(("reply", "abstained"), [("Twelve hours.", False), ("I could not find this.", True)])
def test_answer_carries_citations_and_marks_refusals(monkeypatch: pytest.MonkeyPatch, reply, abstained):
    passages = [Document("x", metadata={"source": "h.md", "chunk": 0, "section": "Delayed baggage"})]
    monkeypatch.setattr(generation, "retrieve_documents", lambda question, k, version, filters: passages)
    monkeypatch.setattr(generation, "generate_answer", lambda question, documents, prompt: reply)
    answer = answer_with_citations("How long?", version="v2")
    assert (answer.text, answer.abstained, answer.sources) == (reply, abstained, ["h.md"])
    assert answer.citations == [Citation(1, "h.md", None, "Delayed baggage")]

from pathlib import Path

import pytest
from pypdf import PdfWriter

from local_rag.errors import LocalRagError
from local_rag.ingestion import load_documents
from local_rag.loaders import load_pdf

from .conftest import SAMPLE_PDF


def test_loads_markdown_with_source_and_hashes(handbook: Path):
    documents = load_documents()
    assert len(documents) == 1
    metadata = documents[0].metadata
    assert metadata["source"] == "handbook.md"
    assert len(metadata["content_hash"]) == 16
    assert metadata["doc_hash"] != metadata["content_hash"]  # doc_hash also covers extra metadata
    assert "twelve hours" in documents[0].page_content


def test_hash_changes_only_when_content_changes(handbook: Path):
    first = load_documents()[0].metadata["doc_hash"]
    assert load_documents()[0].metadata["doc_hash"] == first
    handbook.write_text(handbook.read_text(encoding="utf-8") + "\nNew line.\n", encoding="utf-8")
    assert load_documents()[0].metadata["doc_hash"] != first


def test_metadata_file_is_merged(handbook: Path, documents_dir: Path):
    (documents_dir / "_metadata.toml").write_text(
        '[files."handbook.md"]\ndepartment = "claims"\nyear = 2026\n', encoding="utf-8"
    )
    metadata = load_documents()[0].metadata
    assert (metadata["department"], metadata["year"]) == ("claims", 2026)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ('[files."missing.md"]\ndepartment = "x"\n', "not in the documents folder"),
        ('[files."handbook.md"]\nsource = "x"\n', "reserved key"),
        ('[files."handbook.md"]\ntags = ["a", "b"]\n', "text, a number, or true/false"),
        ("not = toml = [", "Could not parse"),
    ],
)
def test_invalid_metadata_file_is_a_clear_error(handbook: Path, documents_dir: Path, body: str, message: str):
    (documents_dir / "_metadata.toml").write_text(body, encoding="utf-8")
    with pytest.raises(LocalRagError, match=message):
        load_documents()


def test_ignores_unsupported_and_empty_files(handbook: Path, documents_dir: Path):
    (documents_dir / "notes.txt").write_text("not loaded", encoding="utf-8")
    (documents_dir / "empty.md").write_text("   \n", encoding="utf-8")
    assert [d.metadata["source"] for d in load_documents()] == ["handbook.md"]


def test_missing_folder_is_a_clear_error():
    with pytest.raises(LocalRagError, match="Documents folder not found"):
        load_documents()


def test_folder_without_documents_is_a_clear_error(documents_dir: Path):
    with pytest.raises(LocalRagError, match="No supported documents"):
        load_documents()


def test_pdf_pages_keep_page_numbers():
    pages = load_pdf(SAMPLE_PDF)
    assert [page.metadata["page"] for page in pages] == [1, 2]
    assert all(page.metadata["source"] == "nps_visitor_safety.pdf" for page in pages)
    assert "202-619-7505" in pages[0].page_content


def test_damaged_pdf_is_a_clear_error(tmp_path: Path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    with pytest.raises(LocalRagError, match="Could not read PDF 'broken.pdf'"):
        load_pdf(path)


def test_encrypted_pdf_is_refused(tmp_path: Path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    path = tmp_path / "locked.pdf"
    with path.open("wb") as handle:
        writer.write(handle)
    with pytest.raises(LocalRagError, match="encrypted"):
        load_pdf(path)


def test_pdf_without_text_suggests_ocr(tmp_path: Path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "scan.pdf"
    with path.open("wb") as handle:
        writer.write(handle)
    with pytest.raises(LocalRagError, match="OCR"):
        load_pdf(path)


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
STYLES = f"""<w:styles xmlns:w="{W_NS}">
<w:style w:type="paragraph" w:styleId="Titel"><w:name w:val="Title"/></w:style>
<w:style w:type="paragraph" w:styleId="Kop2"><w:name w:val="heading 2"/></w:style>
<w:style w:type="paragraph" w:styleId="Custom"><w:name w:val="My Section"/>
<w:pPr><w:outlineLvl w:val="2"/></w:pPr></w:style>
</w:styles>"""


def _paragraph(text: str, style: str | None = None) -> str:
    props = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{props}<w:r><w:t>{text}</w:t></w:r></w:p>"


def make_docx(path: Path, body: str, styles: str | None = STYLES) -> Path:
    import zipfile

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", f'<w:document xmlns:w="{W_NS}"><w:body>{body}</w:body></w:document>')
        if styles:
            archive.writestr("word/styles.xml", styles)
    return path


def test_docx_headings_become_markdown_and_tables_keep_order(documents_dir: Path):
    table = (
        "<w:tbl><w:tr><w:tc>" + _paragraph("Item") + "</w:tc><w:tc>" + _paragraph("Limit") + "</w:tc></w:tr>"
        "<w:tr><w:tc>" + _paragraph("Baggage") + "</w:tc><w:tc>" + _paragraph("$300") + "</w:tc></w:tr></w:tbl>"
    )
    body = (
        _paragraph("Policy", "Titel")
        + _paragraph("Delayed  baggage", "Kop2")
        + _paragraph("Claims within 30 days.")
        + table
        + _paragraph("Notes", "Custom")
        + "<w:sdt><w:sdtContent>"
        + _paragraph("Inside a content control.")
        + "</w:sdtContent></w:sdt>"
    )
    make_docx(documents_dir / "policy.docx", body)
    documents = load_documents()
    assert [d.metadata["source"] for d in documents] == ["policy.docx"]
    assert documents[0].page_content == (
        "# Policy\n\n## Delayed baggage\n\nClaims within 30 days.\n\n"
        "Item | Limit\nBaggage | $300\n\n### Notes\n\nInside a content control."
    )


def test_docx_without_styles_is_plain_text(documents_dir: Path):
    make_docx(documents_dir / "plain.docx", _paragraph("Heading-like", "Heading1") + _paragraph("Body."), styles=None)
    assert load_documents()[0].page_content == "Heading-like\n\nBody."


def test_docx_headings_drive_heading_chunking(documents_dir: Path):
    from local_rag.chunkers import split_documents

    body = _paragraph("Trip delays", "Kop2") + _paragraph("Meals up to $200.") + _paragraph("Baggage", "Kop2")
    make_docx(documents_dir / "policy.docx", body + _paragraph("Essentials up to $300."))
    chunks = split_documents(load_documents(), strategy="markdown_headings")
    assert [c.metadata["section"] for c in chunks] == ["Trip delays", "Baggage"]


def test_damaged_docx_is_a_clear_error(documents_dir: Path):
    (documents_dir / "broken.docx").write_bytes(b"not a zip file")
    with pytest.raises(LocalRagError, match="Could not read DOCX 'broken.docx'"):
        load_documents()


def test_loads_subfolders_and_skips_hidden_and_lock_files(handbook: Path, documents_dir: Path):
    (documents_dir / "tax" / "payroll").mkdir(parents=True)
    (documents_dir / "tax" / "payroll" / "guide.md").write_text("Payroll guide.", encoding="utf-8")
    (documents_dir / ".git").mkdir()
    (documents_dir / ".git" / "notes.md").write_text("hidden", encoding="utf-8")
    (documents_dir / ".draft.md").write_text("hidden", encoding="utf-8")
    (documents_dir / "~$report.docx").write_bytes(b"Word lock file")
    (documents_dir / "_metadata.toml").write_text(
        '[files."tax/payroll/guide.md"]\ncategory = "employment-tax"\n', encoding="utf-8"
    )
    documents = load_documents()
    assert [d.metadata["source"] for d in documents] == ["handbook.md", "tax/payroll/guide.md"]
    assert documents[1].metadata["category"] == "employment-tax"


def test_subfolders_can_be_turned_off(handbook: Path, documents_dir: Path, configure):
    (documents_dir / "tax").mkdir()
    (documents_dir / "tax" / "guide.md").write_text("Payroll guide.", encoding="utf-8")
    configure(include_subfolders="false")
    assert [d.metadata["source"] for d in load_documents()] == ["handbook.md"]


def test_windows_line_endings_do_not_leak_into_text_or_headings(documents_dir: Path):
    from local_rag.chunkers import split_documents

    (documents_dir / "crlf.md").write_bytes(b"# Payroll\r\n\r\nDeposit monthly.\r\n## Deadlines\rFile by April.")
    documents = load_documents()
    assert "\r" not in documents[0].page_content
    chunks = split_documents(documents, strategy="markdown_headings")
    assert [c.metadata["section"] for c in chunks] == ["Payroll", "Deadlines"]


def test_sources_limit_which_files_are_read(handbook, documents_dir: Path):
    # A damaged file outside `sources` must not be opened: a small index over a large
    # folder reads only its own files.
    (documents_dir / "broken.pdf").write_bytes(b"not a pdf")
    documents = load_documents(documents_dir=documents_dir, sources=("handbook.md",))
    assert {d.metadata["source"] for d in documents} == {"handbook.md"}
    with pytest.raises(LocalRagError, match="check the index's sources"):
        load_documents(documents_dir=documents_dir, sources=("missing.md",))

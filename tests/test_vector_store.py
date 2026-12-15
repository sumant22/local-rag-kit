"""Index and retrieve against a temporary Chroma folder with fake embeddings (no Ollama)."""

from pathlib import Path

import pytest

from local_rag.errors import LocalRagError
from local_rag.indexes import get_index
from local_rag.ingestion import index_documents
from local_rag.providers import list_indexed_chunks
from local_rag.retrieval import parse_filters, retrieve_documents

from .conftest import HANDBOOK

OTHER = "# Other\n\nRental cars are not covered by this sample document.\n"


def stored_ids(version: str = "v2") -> dict[str, dict]:
    return list_indexed_chunks(get_index(version).collection)


def test_first_index_is_a_full_build(handbook: Path, fake_embeddings):
    report = index_documents("v2")
    assert (report.mode, report.reason) == ("full", "no existing index")
    assert report.added == ["handbook.md"]
    assert report.total_chunks == report.chunks_added >= 1
    documents = retrieve_documents("baggage", k=report.total_chunks, version="v2")
    assert {d.metadata["source"] for d in documents} == {"handbook.md"}


def test_unchanged_documents_are_skipped(handbook: Path, fake_embeddings):
    first = index_documents("v2")
    second = index_documents("v2")
    assert second.mode == "incremental"
    assert second.unchanged == ["handbook.md"]
    assert (second.chunks_added, second.chunks_deleted) == (0, 0)
    assert second.total_chunks == first.total_chunks


def test_editing_one_document_replaces_only_its_chunks(handbook: Path, documents_dir: Path, fake_embeddings):
    (documents_dir / "other.md").write_text(OTHER, encoding="utf-8")
    index_documents("v2")
    other_ids = {i for i, meta in stored_ids().items() if meta["source"] == "other.md"}

    handbook.write_text(HANDBOOK.replace("$300", "$350"), encoding="utf-8")
    report = index_documents("v2")

    assert (report.updated, report.unchanged) == (["handbook.md"], ["other.md"])
    after = stored_ids()
    assert {i for i, meta in after.items() if meta["source"] == "other.md"} == other_ids
    handbook_hashes = {meta["doc_hash"] for meta in after.values() if meta["source"] == "handbook.md"}
    assert len(handbook_hashes) == 1  # no chunks of the old version remain
    texts = " ".join(d.page_content for d in retrieve_documents("baggage", k=20, version="v2"))
    assert "$350" in texts and "$300" not in texts


def test_deleted_document_is_removed(handbook: Path, documents_dir: Path, fake_embeddings):
    other = documents_dir / "other.md"
    other.write_text(OTHER, encoding="utf-8")
    index_documents("v2")
    other.unlink()
    report = index_documents("v2")
    assert report.deleted == ["other.md"]
    assert {meta["source"] for meta in stored_ids().values()} == {"handbook.md"}


def test_duplicate_content_is_indexed_once(handbook: Path, documents_dir: Path, fake_embeddings):
    (documents_dir / "zz_copy.md").write_text(HANDBOOK, encoding="utf-8")
    report = index_documents("v2")
    assert report.added == ["handbook.md"]
    assert report.duplicates == [("zz_copy.md", "handbook.md")]
    assert {meta["source"] for meta in stored_ids().values()} == {"handbook.md"}


def test_full_flag_rebuilds(handbook: Path, fake_embeddings):
    index_documents("v2")
    report = index_documents("v2", full=True)
    assert (report.mode, report.reason, report.added) == ("full", "requested with --full", ["handbook.md"])


def test_changed_chunking_forces_full_rebuild(handbook: Path, fake_embeddings, configure):
    index_documents("v2")
    configure(chunk_size=120, chunk_overlap=10)
    report = index_documents("v2")
    assert (report.mode, report.reason) == ("full", "chunking or text-cleaning settings changed")


def test_changed_embedding_model_forces_full_rebuild(handbook: Path, fake_embeddings, configure):
    index_documents("v2")
    configure(embedding_model="other-embedder")
    report = index_documents("v2")
    assert (report.mode, report.reason) == ("full", "embedding model changed")


def test_metadata_file_adds_filterable_metadata(handbook: Path, documents_dir: Path, fake_embeddings):
    (documents_dir / "other.md").write_text(OTHER, encoding="utf-8")
    (documents_dir / "_metadata.toml").write_text(
        '[files."handbook.md"]\ndepartment = "claims"\n[files."other.md"]\ndepartment = "sales"\n',
        encoding="utf-8",
    )
    index_documents("v2")
    found = retrieve_documents("anything", k=20, version="v2", filters={"department": "sales"})
    assert {d.metadata["source"] for d in found} == {"other.md"}
    assert all(d.metadata["department"] == "sales" for d in found)
    with pytest.raises(LocalRagError, match="match the filter department=legal"):
        retrieve_documents("anything", version="v2", filters={"department": "legal"})


def test_editing_metadata_reindexes_that_document(handbook: Path, documents_dir: Path, fake_embeddings):
    meta = documents_dir / "_metadata.toml"
    meta.write_text('[files."handbook.md"]\ndepartment = "claims"\n', encoding="utf-8")
    index_documents("v2")
    meta.write_text('[files."handbook.md"]\ndepartment = "travel"\n', encoding="utf-8")
    report = index_documents("v2")
    assert report.updated == ["handbook.md"]
    assert {m["department"] for m in stored_ids().values()} == {"travel"}


def test_parse_filters():
    assert parse_filters(["department=claims", "page=2"]) == {"department": "claims", "page": 2}
    assert parse_filters(None) == {}
    with pytest.raises(LocalRagError, match="key=value"):
        parse_filters(["department"])


def test_v1_only_indexes_the_baseline_handbook(handbook: Path, fake_embeddings):
    with pytest.raises(LocalRagError, match="travel_handbook.md"):
        index_documents("v1")


def test_missing_index_is_a_clear_error():
    with pytest.raises(LocalRagError, match="No local index found"):
        retrieve_documents("question", version="v2")


def test_query_with_different_embedding_model_is_refused(handbook: Path, fake_embeddings, configure):
    index_documents("v2")
    configure(embedding_model="other-embedder")
    with pytest.raises(LocalRagError, match="Re-index"):
        retrieve_documents("question", version="v2")


def test_empty_question_is_rejected(handbook: Path, fake_embeddings):
    index_documents("v2")
    with pytest.raises(LocalRagError, match="Enter a question"):
        retrieve_documents("   ", version="v2")


def test_unknown_version_is_rejected():
    with pytest.raises(LocalRagError, match="Unknown index version"):
        retrieve_documents("question", version="v9")


def _many_chunks(documents_dir: Path, configure) -> None:
    """Two documents of several small chunks each (chunk size 60)."""
    configure(chunk_size=60, chunk_overlap=0, embed_batch_size=2)
    (documents_dir / "a.md").write_text(" ".join(f"Alpha sentence {n}." for n in range(20)), encoding="utf-8")
    (documents_dir / "b.md").write_text(" ".join(f"Beta sentence {n}." for n in range(20)), encoding="utf-8")


def test_embeds_in_batches_with_progress(documents_dir: Path, configure, fake_embeddings):
    _many_chunks(documents_dir, configure)
    calls: list[tuple[int, int]] = []
    report = index_documents("v2", progress=lambda done, total: calls.append((done, total)))
    total = report.chunks_added
    assert total > 4
    assert calls[-1] == (total, total)
    assert [done for done, _ in calls] == [min(n, total) for n in range(2, total + 2, 2)]  # one call per batch of 2


def test_stopped_run_keeps_only_complete_documents_and_resumes(
    documents_dir: Path, configure, fake_embeddings, monkeypatch: pytest.MonkeyPatch
):
    from local_rag.chunkers import split_documents
    from local_rag.ingestion import load_documents

    _many_chunks(documents_dir, configure)
    a_chunks = sum(1 for c in split_documents(load_documents()) if c.metadata["source"] == "a.md")
    fail_at = -(-a_chunks // 2) + 2  # one batch after a.md is complete: b.md is partly stored
    real = fake_embeddings.embed_documents
    calls = {"n": 0}

    def failing(texts: list[str]) -> list[list[float]]:
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise ConnectionError("Ollama stopped")
        return real(texts)

    monkeypatch.setattr(fake_embeddings, "embed_documents", failing)
    with pytest.raises(ConnectionError):
        index_documents("v2")
    assert {meta["source"] for meta in stored_ids().values()} == {"a.md"}  # partial b.md removed

    monkeypatch.setattr(fake_embeddings, "embed_documents", real)
    report = index_documents("v2")
    assert (report.mode, report.unchanged, report.added) == ("incremental", ["a.md"], ["b.md"])


def test_unreadable_file_is_reported_and_others_indexed(handbook: Path, documents_dir: Path, fake_embeddings):
    (documents_dir / "broken.pdf").write_bytes(b"not a pdf")
    report = index_documents("v2")
    assert report.added == ["handbook.md"]
    assert [source for source, _ in report.failed] == ["broken.pdf"]
    assert "Could not read PDF 'broken.pdf'" in report.failed[0][1]


def test_file_that_breaks_later_keeps_its_old_chunks(handbook: Path, documents_dir: Path, fake_embeddings):
    other = documents_dir / "other.md"
    other.write_text(OTHER, encoding="utf-8")
    index_documents("v2")
    before = {i for i, meta in stored_ids().items() if meta["source"] == "other.md"}
    other.write_bytes(b"\xff\xfe\x00 invalid utf-8 \xc3")
    report = index_documents("v2")
    assert ([s for s, _ in report.failed], report.deleted) == (["other.md"], [])
    assert {i for i, meta in stored_ids().items() if meta["source"] == "other.md"} == before


def test_on_file_error_stop_aborts(handbook: Path, documents_dir: Path, fake_embeddings, configure):
    configure(on_file_error="stop")
    (documents_dir / "broken.pdf").write_bytes(b"not a pdf")
    with pytest.raises(LocalRagError, match="Could not read PDF 'broken.pdf'"):
        index_documents("v2")


def test_all_files_failing_is_a_clear_error(documents_dir: Path, fake_embeddings):
    (documents_dir / "broken.pdf").write_bytes(b"not a pdf")
    with pytest.raises(LocalRagError, match="No documents could be loaded.*1 file"):
        index_documents("v2")

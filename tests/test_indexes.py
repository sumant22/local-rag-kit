"""Index profiles come from the indexes file, so new indexes need configuration, not code."""

from pathlib import Path

import pytest

from local_rag import cli
from local_rag.errors import LocalRagError
from local_rag.indexes import get_index, index_names, load_index_profiles
from local_rag.ingestion import index_documents
from local_rag.retrieval import retrieve_documents


def write_indexes(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "indexes.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_sample_indexes_keep_their_collections_and_chunking():
    # Renaming a collection would orphan the stored index, so these are pinned.
    # Other indexes (the IRS pilot) may be added; the sample ones stay exactly as they are.
    samples = {name: p for name, p in load_index_profiles().items() if name in ("v1", "v2", "v3")}
    assert {name: (p.collection, p.chunking, p.sources) for name, p in samples.items()} == {
        "v1": ("cedar_handbook", "fixed", ("travel_handbook.md",)),
        "v2": ("cedar_handbook_v2", "fixed", None),
        "v3": ("cedar_handbook_v3", "markdown_headings", None),
    }
    assert all(p.prompt == "default" and p.documents_dir is None for p in samples.values())


def test_a_new_index_with_its_own_documents_folder(tmp_path: Path, configure, fake_embeddings):
    corpus = tmp_path / "corpus"
    (corpus / "tax").mkdir(parents=True)
    payroll = corpus / "tax" / "payroll.md"
    payroll.write_text("# Payroll\n\nDeposit withheld taxes monthly.", encoding="utf-8", newline="\n")
    indexes_file = write_indexes(
        tmp_path,
        "[indexes.irs]\n"
        'collection = "irs_pilot"\n'
        'chunking = "markdown_headings"\n'
        f'documents_dir = "{corpus.as_posix()}"\n',
    )
    configure(indexes_file=indexes_file, default_collection_version="irs")
    assert index_names() == ("irs",)
    report = index_documents("irs")
    assert report.added == ["tax/payroll.md"]
    documents = retrieve_documents("When are withheld taxes deposited?")
    assert documents[0].metadata["section"] == "Payroll"


def test_unknown_index_lists_the_known_ones():
    with pytest.raises(LocalRagError, match="Unknown index version 'v9'. Choose one of: v1, v2, v3"):
        get_index("v9")


def test_unknown_chunking_in_a_profile_is_a_clear_error(tmp_path: Path, configure, handbook, fake_embeddings):
    configure(indexes_file=write_indexes(tmp_path, '[indexes.x]\ncollection = "x"\nchunking = "semantic"\n'))
    with pytest.raises(LocalRagError, match="unknown chunking strategy 'semantic'"):
        index_documents("x")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("", "defines no indexes"),
        ("[indexes.a]\nchunking = 'fixed'\n", "'collection' must be non-empty text"),
        ("[indexes.a]\ncollection = 'a'\nchunk = 'fixed'\n", "unknown key\\(s\\) chunk"),
        ("[indexes.a]\ncollection = 'same'\n[indexes.b]\ncollection = 'same'\n", "same collection \\(same\\)"),
        ("[indexes.'a b']\ncollection = 'a'\n", "letters, digits"),
        ("[indexes.a]\ncollection = 'a'\nsources = []\n", "non-empty list"),
        ("[indexes.a]\ncollection = 'a'\nprompt = '../x'\n", "prompt folder name"),
        ("[indexes.a\ncollection = 'a'\n", "Could not parse"),
    ],
)
def test_invalid_indexes_file_is_a_clear_error(tmp_path: Path, configure, body: str, message: str):
    configure(indexes_file=write_indexes(tmp_path, body))
    with pytest.raises(LocalRagError, match=message):
        load_index_profiles()


def test_missing_indexes_file_names_the_setting(tmp_path: Path, configure):
    configure(indexes_file=tmp_path / "missing.toml")
    with pytest.raises(LocalRagError, match="RAG_INDEXES_FILE"):
        load_index_profiles()


def test_cli_offers_the_configured_index_names(tmp_path: Path, configure):
    settings = configure(indexes_file=write_indexes(tmp_path, '[indexes.irs]\ncollection = "irs_pilot"\n'))
    parser = cli.build_parser(settings)
    assert parser.parse_args(["index", "--version", "irs"]).version == "irs"
    with pytest.raises(SystemExit):
        parser.parse_args(["index", "--version", "v1"])

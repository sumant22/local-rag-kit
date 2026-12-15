"""Retrieval methods: BM25 keyword search, rank fusion, the registry, and per-index choice."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from local_rag import register_retriever, retrieval_methods
from local_rag.errors import LocalRagError
from local_rag.ingestion import index_documents
from local_rag.retrieval import retrieval_method, retrieval_signature, retrieve_documents
from local_rag.retrieval.keyword import BM25Index, keyword_index, reciprocal_rank_fusion, tokenize


def doc(text: str, id: str | None = None, **metadata) -> Document:
    return Document(page_content=text, id=id, metadata=metadata)


def test_tokenize_splits_form_numbers_and_amounts():
    assert tokenize("Form 1099-NEC: $184,500.") == ["form", "1099", "nec", "184", "500"]


def test_bm25_prefers_rare_exact_terms():
    documents = [
        doc("Use the form to report income on the form."),
        doc("Elect a Trump account on Form 4547."),
        doc("The form is filed every year with the form instructions."),
    ]
    index = BM25Index(documents)
    assert index.search("Which form elects a Trump account? Form 4547", 3)[0] is documents[1]
    assert index.search("nothing matches here zzz", 3) == []


def test_bm25_applies_metadata_filters():
    documents = [doc("baggage delay", source="a.md"), doc("baggage delay baggage", source="b.md")]
    assert BM25Index(documents).search("baggage", 5, {"source": "a.md"}) == [documents[0]]


def test_rank_fusion_rewards_agreement_and_keeps_order_on_ties():
    a, b, c = doc("a", id="a"), doc("b", id="b"), doc("c", id="c")
    assert reciprocal_rank_fusion([[a, b], [b, c]], rrf_k=60) == [b, a, c]
    assert reciprocal_rank_fusion([[a], [c]], rrf_k=60) == [a, c]


def test_registry_lists_built_in_methods_and_accepts_plugins(monkeypatch: pytest.MonkeyPatch):
    from local_rag import retrieval

    monkeypatch.setattr(retrieval, "_RETRIEVERS", dict(retrieval._RETRIEVERS))
    assert retrieval_methods()[:3] == ("vector", "keyword", "hybrid")
    register_retriever("first_chunk", lambda question, k, version, filters: [doc("x")])
    assert "first_chunk" in retrieval_methods()
    with pytest.raises(LocalRagError, match="only letters"):
        register_retriever("bad name", lambda *args: [])


def test_method_comes_from_the_index_else_the_setting(tmp_path: Path, configure):
    indexes = tmp_path / "indexes.toml"
    indexes.write_text(
        '[indexes.plain]\ncollection = "p"\n[indexes.mixed]\ncollection = "m"\nretrieval = "hybrid"\n'
        '[indexes.odd]\ncollection = "o"\nretrieval = "magic"\n',
        encoding="utf-8",
    )
    configure(indexes_file=indexes, retrieval_method="keyword")
    assert retrieval_method("plain") == "keyword"
    assert retrieval_method("mixed") == "hybrid"
    assert retrieval_signature("plain") == "keyword(k1=1.5,b=0.75)"
    assert retrieval_signature("mixed") == "hybrid(candidates=20,rrf_k=60,k1=1.5,b=0.75)"
    with pytest.raises(LocalRagError, match="Unknown retrieval method 'magic'"):
        retrieval_method("odd")


@pytest.mark.parametrize("method", ["keyword", "hybrid"])
def test_keyword_and_hybrid_search_a_real_index(handbook: Path, fake_embeddings, configure, method):
    configure(retrieval_method=method)
    index_documents("v2")
    found = retrieve_documents("checked baggage twelve hours", k=1, version="v2")
    assert "twelve hours" in found[0].page_content


def test_keyword_index_is_rebuilt_after_reindexing(handbook: Path, fake_embeddings, configure):
    configure(retrieval_method="keyword")
    index_documents("v2")
    first = keyword_index("cedar_handbook_v2", 1.5, 0.75)
    assert keyword_index("cedar_handbook_v2", 1.5, 0.75) is first  # unchanged: reused
    handbook.write_text(handbook.read_text(encoding="utf-8").replace("$300", "$350"), encoding="utf-8")
    index_documents("v2")
    second = keyword_index("cedar_handbook_v2", 1.5, 0.75)
    assert second is not first
    assert "$350" in retrieve_documents("baggage reimburses", k=1, version="v2")[0].page_content


def test_keyword_search_without_matching_words_says_so(handbook: Path, fake_embeddings, configure):
    configure(retrieval_method="keyword")
    index_documents("v2")
    with pytest.raises(LocalRagError, match="contains a word of the question"):
        retrieve_documents("zzz qqq", version="v2")


def test_rerank_orders_by_score_and_keeps_ties_in_retrieval_order():
    from local_rag.retrieval import rerank

    a, b, c = doc("a"), doc("b"), doc("c")
    assert rerank("q", [a, b, c], lambda question, texts: [0.1, 0.9, 0.1]) == [b, a, c]
    with pytest.raises(LocalRagError, match="2 scores for 3 chunks"):
        rerank("q", [a, b, c], lambda question, texts: [1.0, 2.0])


def test_reranker_reorders_candidates_and_is_recorded(
    handbook: Path, fake_embeddings, configure, monkeypatch: pytest.MonkeyPatch
):
    from local_rag import providers

    seen: list[int] = []

    def prefers_twelve_hours(settings):
        def score(question, texts):
            seen.append(len(texts))
            return [float("twelve hours" in text) for text in texts]

        return score

    monkeypatch.setitem(providers.RERANKER_PROVIDERS, "fastembed", prefers_twelve_hours)
    configure(reranker="fastembed", rerank_candidates=50, chunk_size=110, chunk_overlap=0)
    index_documents("v2")
    found = retrieve_documents("zzz unrelated words", k=1, version="v2")
    assert "twelve hours" in found[0].page_content
    assert seen and seen[0] > 1  # scored more candidates than the one returned
    assert retrieval_signature("v2").endswith("+rerank(fastembed/Xenova/ms-marco-MiniLM-L-12-v2,candidates=50)")


def test_missing_rerank_extra_is_explained(configure, monkeypatch: pytest.MonkeyPatch):
    import builtins

    from local_rag.providers import fastembed, get_reranker

    real_import = builtins.__import__

    def no_fastembed(name, *args, **kwargs):
        if name.startswith("fastembed"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_fastembed)
    fastembed._cross_encoder.cache_clear()
    configure(reranker="fastembed")
    with pytest.raises(LocalRagError, match="uv sync --extra rerank"):
        get_reranker()("q", ["text"])

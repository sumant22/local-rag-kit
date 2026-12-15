"""Keyword retrieval: BM25 over the chunks already stored in an index.

Embeddings match meaning but can miss exact tokens such as form numbers ("4547") or
amounts; BM25 scores chunks by the query words they contain, weighting rare words up.
The keyword index is built in memory from the stored chunks (no re-embedding, no extra
files) and reused while the stored chunk IDs are unchanged. IDs contain each document's
content hash, so any re-index invalidates it.

Pure Python on purpose: small enough to read, no extra dependency.
"""

import hashlib
import math
import re
from collections import Counter

from langchain_core.documents import Document

from ..providers import list_stored_chunk_ids, list_stored_chunks

_TOKEN = re.compile(r"[a-z0-9]+")


def matches(metadata: dict, filters: dict) -> bool:
    """Every filter key matches: equal to its value, or one of its values when it is a list."""
    for key, wanted in filters.items():
        value = metadata.get(key)
        if value not in wanted if isinstance(wanted, list) else value != wanted:
            return False
    return True


def tokenize(text: str) -> list[str]:
    """Lower-case letters and digits; "Form 1099-NEC" -> ["form", "1099", "nec"]."""
    return _TOKEN.findall(text.lower())


class BM25Index:
    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = documents
        self.k1, self.b = k1, b
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}  # term -> [(document position, count)]
        for position, document in enumerate(documents):
            terms = tokenize(document.page_content)
            self.lengths.append(len(terms))
            for term, count in Counter(terms).items():
                self.postings.setdefault(term, []).append((position, count))
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

    def idf(self, term: str) -> float:
        frequency = len(self.postings.get(term, ()))
        return math.log((len(self.documents) - frequency + 0.5) / (frequency + 0.5) + 1)

    def search(self, query: str, n: int, filters: dict | None = None) -> list[Document]:
        """The n best-scoring documents that contain at least one query word and match `filters`."""
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for position, count in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.lengths[position] / (self.average_length or 1)
                scores[position] = scores.get(position, 0.0) + idf * count * (self.k1 + 1) / (count + self.k1 * norm)
        ranked = sorted(scores, key=lambda position: (-scores[position], position))
        results = []
        for position in ranked:
            document = self.documents[position]
            if filters and not matches(document.metadata, filters):
                continue
            results.append(document)
            if len(results) == n:
                break
        return results


_CACHE: dict[str, tuple[str, BM25Index]] = {}


def _fingerprint(ids: list[str], k1: float, b: float) -> str:
    return hashlib.sha256("|".join([str(k1), str(b), *sorted(ids)]).encode()).hexdigest()


def keyword_index(collection: str, k1: float, b: float) -> BM25Index:
    """The BM25 index of a collection, rebuilt only when its stored chunks changed.

    Reading only the IDs to check takes about 0.2 s for 29,000 chunks; reading every
    chunk and building the index takes about 3 s, so that happens once per change.
    """
    fingerprint = _fingerprint(list_stored_chunk_ids(collection), k1, b)
    cached = _CACHE.get(collection)
    if cached is None or cached[0] != fingerprint:
        cached = (fingerprint, BM25Index(list_stored_chunks(collection), k1=k1, b=b))
        _CACHE[collection] = cached
    return cached[1]


def reciprocal_rank_fusion(rankings: list[list[Document]], rrf_k: int) -> list[Document]:
    """Merge rankings by summing 1 / (rrf_k + rank); chunks found by several methods rise.

    Uses ranks, not scores, so vector distances and BM25 scores need no common scale.
    Chunks are matched by ID; ties keep the order of the first ranking.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, Document] = {}
    for ranking in rankings:
        for rank, document in enumerate(ranking, 1):
            key = str(document.id) if document.id is not None else document.page_content
            scores[key] = scores.get(key, 0.0) + 1 / (rrf_k + rank)
            first_seen.setdefault(key, document)
    order = {key: position for position, key in enumerate(first_seen)}
    return [first_seen[key] for key in sorted(scores, key=lambda key: (-scores[key], order[key]))]

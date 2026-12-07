"""Evidence retrieval.

Retrievers over a local corpus share one interface ``search(query, k) -> list[(Doc, score)]``:

* BM25 (lexical, default; no model download)
* TF-IDF cosine (lexical baseline)
* Dense bi-encoder via sentence-transformers (optional extra dependency)

``HybridRetriever`` merges several of them with Reciprocal Rank Fusion (RRF).
"""
from __future__ import annotations

import re
from typing import Protocol

import numpy as np

from .datasets import Doc as Passage

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an the and or of to in on for with by is are was were be been being it its this that these those "
    "as at from has have had not no but if than then so such can could will would should may might do does did "
    "into over under about more most less very also which who whom whose what when where why how".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def _doc_text(p: Passage) -> str:
    # The article title is a strong topical signal, so it is indexed with the sentence.
    return f"{p.title} {p.text}"


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, corpus: list[Passage], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.corpus = corpus
        self.bm25 = BM25Okapi([tokenize(_doc_text(p)) for p in corpus], k1=k1, b=b)

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-scores)[:k]
        return [(self.corpus[i], float(scores[i])) for i in idx if scores[i] > 0]


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, corpus: list[Passage]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.corpus = corpus
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.matrix = self.vec.fit_transform([_doc_text(p) for p in corpus])

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        q = self.vec.transform([query])
        scores = (self.matrix @ q.T).toarray().ravel()
        idx = np.argsort(-scores)[:k]
        return [(self.corpus[i], float(scores[i])) for i in idx if scores[i] > 0]


class DenseRetriever:
    """Bi-encoder retrieval. Requires `pip install sentence-transformers`."""

    name = "dense"

    def __init__(self, corpus: list[Passage], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.corpus = corpus
        self.model = SentenceTransformer(model_name)
        self.emb = self.model.encode([_doc_text(p) for p in corpus], batch_size=64,
                                     normalize_embeddings=True, show_progress_bar=True)

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        idx = np.argsort(-scores)[:k]
        return [(self.corpus[i], float(scores[i])) for i in idx]


class HybridRetriever:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (c + rank_r(d))."""

    def __init__(self, retrievers: list, c: int = 60, depth: int = 50):
        self.retrievers = retrievers
        self.c = c
        self.depth = depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        fused: dict[str, float] = {}
        lookup: dict[str, Passage] = {}
        for r in self.retrievers:
            for rank, (p, _) in enumerate(r.search(query, self.depth)):
                fused[p.pid] = fused.get(p.pid, 0.0) + 1.0 / (self.c + rank + 1)
                lookup[p.pid] = p
        best = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [(lookup[pid], s) for pid, s in best]


def build_retriever(corpus: list[Passage], kind: str = "bm25"):
    kind = kind.lower()
    if kind == "bm25":
        return BM25Retriever(corpus)
    if kind == "tfidf":
        return TfidfRetriever(corpus)
    if kind == "dense":
        return DenseRetriever(corpus)
    if kind == "hybrid":
        parts = [BM25Retriever(corpus)]
        try:
            parts.append(DenseRetriever(corpus))
        except ImportError:
            parts.append(TfidfRetriever(corpus))
        return HybridRetriever(parts)
    raise ValueError(f"Unknown retriever '{kind}'")

"""Lightweight Hybrid Retrieval RAG: BM25 + TF-IDF/SVD-LSA Dense Vectors + RRF.

Runs 100% offline with scikit-learn so retrieval behavior (exact code hits via BM25
vs lexical/character-ngram latent semantics via SVD-LSA + Reciprocal Rank Fusion)
can be benchmarked deterministically without external embedding APIs.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """Fuse multiple ranked index lists via Reciprocal Rank Fusion (RRF)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


class HybridRAGRetriever:
    """Combines BM25 sparse ranking with char-ngram TF-IDF + SVD-LSA dense similarity via RRF."""

    def __init__(self, docs: Sequence[Document], lsa_dims: int = 16, rrf_k: int = 60) -> None:
        if len(docs) < 2:
            raise ValueError("HybridRAGRetriever requires at least 2 documents.")
        self.docs = list(docs)
        self.rrf_k = int(rrf_k)

        # Sparse BM25 index
        self._tokens = [tokenize(d.text) for d in self.docs]
        self._counts = [Counter(t) for t in self._tokens]
        self._n = len(self.docs)
        self._avgdl = sum(len(t) for t in self._tokens) / self._n
        self._dfs: Counter[str] = Counter()
        for c in self._counts:
            self._dfs.update(c.keys())

        # Dense char-ngram TF-IDF + TruncatedSVD LSA index
        texts = [d.text for d in self.docs]
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        tfidf = self._vectorizer.fit_transform(texts)
        dims = max(1, min(lsa_dims, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=dims, random_state=42)
        self._norm = Normalizer(copy=False)
        self._dense_matrix = self._norm.fit_transform(self._svd.fit_transform(tfidf))

    def rank_bm25(self, query: str) -> list[int]:
        q_tokens = tokenize(query)
        scores = []
        for i, c in enumerate(self._counts):
            score = 0.0
            dl = len(self._tokens[i])
            for term in q_tokens:
                tf = c.get(term, 0)
                if not tf:
                    continue
                df = self._dfs[term]
                idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
                norm = 1.0 - 0.75 + 0.75 * dl / max(self._avgdl, 1e-9)
                score += idf * (tf * 2.5) / (tf + 1.5 * norm)
            scores.append(score)
        return sorted(range(self._n), key=lambda i: (-scores[i], i))

    def rank_lsa(self, query: str) -> list[int]:
        q_vec = self._norm.transform(self._svd.transform(self._vectorizer.transform([query])))
        sims = cosine_similarity(q_vec, self._dense_matrix)[0]
        return sorted(range(self._n), key=lambda i: (-float(sims[i]), i))

    def search(self, query: str, *, mode: str = "hybrid", top_k: int = 3) -> list[Document]:
        if mode == "bm25":
            order = self.rank_bm25(query)
        elif mode == "lsa":
            order = self.rank_lsa(query)
        elif mode == "hybrid":
            order = reciprocal_rank_fusion([self.rank_bm25(query), self.rank_lsa(query)], k=self.rrf_k)
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        return [self.docs[i] for i in order[:top_k]]


def evaluate_retriever(
    retriever: HybridRAGRetriever,
    queries: Sequence[tuple[str, set[str]]],
    *,
    top_k: int = 3,
) -> dict[str, dict[str, float]]:
    """Evaluate Recall@K and MRR across bm25, lsa, and rrf hybrid modes."""
    summary: dict[str, dict[str, float]] = {}
    for mode in ("bm25", "lsa", "hybrid"):
        recalls = []
        mrrs = []
        for q, expected in queries:
            ranked_ids = [d.doc_id for d in retriever.search(q, mode=mode, top_k=len(retriever.docs))]
            top_ids = ranked_ids[:top_k]
            hits = set(top_ids) & expected
            recalls.append(len(hits) / max(len(expected), 1))
            rr = next((1.0 / (idx + 1) for idx, doc_id in enumerate(ranked_ids) if doc_id in expected), 0.0)
            mrrs.append(rr)
        summary[mode] = {
            f"recall@{top_k}": sum(recalls) / len(recalls),
            "mrr": sum(mrrs) / len(mrrs),
        }
    return summary

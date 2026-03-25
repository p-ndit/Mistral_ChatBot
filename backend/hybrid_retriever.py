"""
hybrid_retriever.py
────────────────────────────────────────────────────────────
Combines FAISS dense retrieval + BM25 sparse retrieval using
Reciprocal Rank Fusion (RRF).

Drop-in replacement for the plain FAISS retriever in engine.py.

Usage in engine.py — replace:
    retriever = faiss_cache[session_id].as_retriever(...)
    retrieved_docs = retriever.invoke(query)

With:
    from hybrid_retriever import HybridRetriever
    retriever = HybridRetriever(faiss_cache[session_id], bm25_cache[session_id])
    retrieved_docs = retriever.retrieve(query, k=6)
"""

from __future__ import annotations
import math
from typing import List
from langchain_core.documents import Document

# BM25 — install: pip install rank_bm25
try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    print("  ⚠️  rank_bm25 not installed. Run: pip install rank_bm25")
    print("       Hybrid retriever will fall back to dense-only.")


def _rrf_score(rank: int, k: int = 60) -> float:
    """Reciprocal Rank Fusion score for a document at `rank` (1-indexed)."""
    return 1.0 / (k + rank)


class BM25Index:
    """Thin wrapper around BM25Okapi that stores the original Documents."""

    def __init__(self, docs: List[Document]):
        self.docs = docs
        tokenized = [d.page_content.lower().split() for d in docs]
        self.bm25 = BM25Okapi(tokenized) if BM25_AVAILABLE else None

    def search(self, query: str, k: int = 20) -> List[Document]:
        if self.bm25 is None:
            return []
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        # pair (score, doc), sort descending, take top-k
        ranked = sorted(
            zip(scores, self.docs), key=lambda x: x[0], reverse=True
        )
        return [doc for _, doc in ranked[:k]]


class HybridRetriever:
    """
    Fuses FAISS (dense) + BM25 (sparse) results via RRF.

    Parameters
    ----------
    faiss_vs      : FAISS vectorstore from faiss_cache
    bm25_index    : BM25Index built from the same documents
    dense_k       : how many dense candidates to pull
    sparse_k      : how many sparse candidates to pull
    final_k       : how many results to return after fusion
    rrf_k         : RRF constant (default 60, don't change unless tuning)
    """

    def __init__(
        self,
        faiss_vs,
        bm25_index: BM25Index | None,
        dense_k: int = 20,
        sparse_k: int = 20,
        final_k: int = 6,
        rrf_k: int = 60,
    ):
        self.faiss_vs = faiss_vs
        self.bm25_index = bm25_index
        self.dense_k = dense_k
        self.sparse_k = sparse_k
        self.final_k = final_k
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int | None = None) -> List[Document]:
        k = k or self.final_k

        # ── Dense retrieval (MMR for diversity) ───────────────
        dense_docs: List[Document] = self.faiss_vs.as_retriever(
            search_type="mmr",
            search_kwargs={"k": self.dense_k, "fetch_k": self.dense_k * 2},
        ).invoke(query)

        # ── Sparse retrieval (BM25) ───────────────────────────
        sparse_docs: List[Document] = []
        if self.bm25_index is not None:
            sparse_docs = self.bm25_index.search(query, k=self.sparse_k)

        # ── RRF fusion ────────────────────────────────────────
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for rank, doc in enumerate(dense_docs, start=1):
            key = doc.page_content[:120]   # use content prefix as key
            scores[key] = scores.get(key, 0.0) + _rrf_score(rank, self.rrf_k)
            doc_map[key] = doc

        for rank, doc in enumerate(sparse_docs, start=1):
            key = doc.page_content[:120]
            scores[key] = scores.get(key, 0.0) + _rrf_score(rank, self.rrf_k)
            doc_map[key] = doc

        # Sort by fused score, return top-k Documents
        ranked_keys = sorted(scores, key=lambda x: scores[x], reverse=True)
        result = [doc_map[key] for key in ranked_keys[:k]]

        print(f"\n  🔀 Hybrid retrieval: {len(dense_docs)} dense + "
              f"{len(sparse_docs)} sparse → {len(result)} fused (RRF)")
        for i, doc in enumerate(result):
            print(f"  [{i+1}] score={scores[doc.page_content[:120]]:.4f} "
                  f"| {doc.page_content[:80].strip()}...")

        return result

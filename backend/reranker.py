"""
reranker.py
────────────────────────────────────────────────────────────
Cross-encoder reranker that scores (query, chunk) pairs and
returns only the highest-confidence documents.

This runs AFTER the hybrid retriever — take top-50 candidates,
rerank, return top-5. Dramatically reduces noise sent to LLM.

Models (choose one — all free, local):
  - cross-encoder/ms-marco-MiniLM-L-6-v2   (fast, general)
  - cross-encoder/ms-marco-MiniLM-L-12-v2  (slower, better)
  - BAAI/bge-reranker-base                  (multilingual)

Install: pip install sentence-transformers
"""

from __future__ import annotations
from typing import List
from langchain_core.documents import Document

try:
    from sentence_transformers import CrossEncoder
    RERANKER_AVAILABLE = True
except ImportError:
    RERANKER_AVAILABLE = False
    print("  ⚠️  sentence-transformers not found. Reranker disabled.")


DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Module-level cache so the model loads only once
_model_cache: dict[str, "CrossEncoder"] = {}


def _get_model(model_name: str) -> "CrossEncoder | None":
    if not RERANKER_AVAILABLE:
        return None
    if model_name not in _model_cache:
        print(f"  📥 Loading reranker model: {model_name} ...")
        _model_cache[model_name] = CrossEncoder(model_name, max_length=512)
        print(f"  ✅ Reranker ready: {model_name}")
    return _model_cache[model_name]


def rerank(
    query: str,
    docs: List[Document],
    top_k: int = 5,
    model_name: str = DEFAULT_MODEL,
) -> List[Document]:
    """
    Score every (query, doc) pair with a cross-encoder and return
    the top_k documents sorted by relevance score.

    Falls back to the original order if the model is unavailable.

    Parameters
    ----------
    query      : user's question
    docs       : candidate documents from retriever
    top_k      : how many to return (default 5)
    model_name : HuggingFace cross-encoder model id

    Returns
    -------
    List[Document] — reranked, trimmed to top_k
    """
    if not docs:
        return docs

    model = _get_model(model_name)
    if model is None:
        print("  ⚠️  Reranker unavailable — returning original order")
        return docs[:top_k]

    pairs = [(query, doc.page_content) for doc in docs]
    scores = model.predict(pairs)

    scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    result = [doc for _, doc in scored[:top_k]]

    print(f"\n  🏆 Reranker: {len(docs)} → {len(result)} docs")
    for i, (score, doc) in enumerate(scored[:top_k]):
        print(f"  [{i+1}] score={score:.3f} | {doc.page_content[:80].strip()}...")

    return result

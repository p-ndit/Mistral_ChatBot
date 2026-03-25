"""
query_transformer.py
────────────────────────────────────────────────────────────
Two query-side optimization techniques:

1. HyDE (Hypothetical Document Embeddings)
   Ask the LLM to write a short hypothetical answer, then embed
   THAT instead of the raw query. Bridges the query-document
   vocabulary gap — especially useful when users write terse
   questions but documents contain rich prose.

2. Multi-query expansion
   Generate N paraphrases of the query, retrieve for each,
   then deduplicate. Increases recall for ambiguous queries.

Usage in engine.py:
    from query_transformer import hyde_transform, expand_query

    # Replace direct retrieval with HyDE:
    search_query = hyde_transform(query, llm)

    # Or multi-query:
    queries = expand_query(query, llm, n=3)
    all_docs = []
    for q in queries:
        all_docs.extend(retriever.invoke(q))
    docs = deduplicate_docs(all_docs)
"""

from __future__ import annotations
import re
from typing import List
from langchain_core.documents import Document


# ── HyDE ──────────────────────────────────────────────────────

HYDE_PROMPT = """Write a short passage (3-5 sentences) that would directly answer this question.
Write as if you are an excerpt from a document that contains the answer.
Do NOT say "I don't know". Always generate a plausible answer.

Question: {question}

Passage:"""


def hyde_transform(query: str, llm) -> str:
    """
    Generate a hypothetical document for the query, then return
    that text for embedding instead of the raw query.

    Parameters
    ----------
    query : original user question
    llm   : ChatOllama or any LangChain chat model

    Returns
    -------
    str — hypothetical document text (use this as the embedding input)
    """
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_template(HYDE_PROMPT)
    chain  = prompt | llm

    try:
        response = chain.invoke({"question": query})
        hypothetical = response.content if hasattr(response, "content") else str(response)
        hypothetical = hypothetical.strip()
        # Strip any <think> tags the model might emit
        hypothetical = re.sub(r"<think>.*?</think>", "", hypothetical, flags=re.DOTALL).strip()
        print(f"\n  🧠 HyDE generated: {hypothetical[:100]}...")
        return hypothetical
    except Exception as e:
        print(f"  ⚠️  HyDE failed ({e}), using original query")
        return query


# ── Multi-query expansion ─────────────────────────────────────

EXPANSION_PROMPT = """Generate {n} different phrasings of the following question.
Return ONLY the questions, one per line, no numbering, no explanation.

Original question: {question}

Paraphrases:"""


def expand_query(query: str, llm, n: int = 3) -> List[str]:
    """
    Generate multiple paraphrases of the query to improve recall.

    Returns
    -------
    List[str] — original query + n paraphrases (deduplicated)
    """
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_template(EXPANSION_PROMPT)
    chain  = prompt | llm

    try:
        response = chain.invoke({"question": query, "n": n})
        raw = response.content if hasattr(response, "content") else str(response)
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        # Keep non-empty, non-duplicate lines
        paraphrases = list(dict.fromkeys(lines))[:n]
        queries = [query] + paraphrases

        print(f"\n  🔄 Query expansion: {len(queries)} queries")
        for i, q in enumerate(queries):
            print(f"  [{i+1}] {q}")

        return queries

    except Exception as e:
        print(f"  ⚠️  Query expansion failed ({e}), using original query")
        return [query]


# ── Deduplication for multi-query ─────────────────────────────

def deduplicate_docs(docs: List[Document], similarity_threshold: int = 120) -> List[Document]:
    """
    Remove near-duplicate documents by comparing content prefixes.

    Parameters
    ----------
    similarity_threshold : compare first N chars — docs matching this prefix
                           are considered duplicates (keep first occurrence)
    """
    seen: set[str] = set()
    result: List[Document] = []
    for doc in docs:
        key = doc.page_content[:similarity_threshold].strip()
        if key not in seen:
            seen.add(key)
            result.append(doc)
    print(f"  🔑 Deduplicated: {len(docs)} → {len(result)} docs")
    return result

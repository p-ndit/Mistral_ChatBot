"""
evaluator.py
────────────────────────────────────────────────────────────
RAG evaluation harness — measures:

  • Faithfulness       — is every claim in the answer grounded in context?
  • Answer relevance   — does the answer actually address the question?
  • Context recall     — does the retrieved context contain the answer?
  • Context precision  — what fraction of retrieved chunks are relevant?

Uses your existing Mistral judge for faithfulness (already in hallucination_judge.py)
and adds LLM-based scoring for the other three metrics.

FastAPI route to add in main.py:
    from evaluator import router as eval_router
    app.include_router(eval_router)

Then call:
    POST /evaluate
    {
      "question":       "What is the candidate's experience?",
      "answer":         "The candidate has 5 years of...",
      "context":        "...retrieved chunks...",
      "ground_truth":   "optional reference answer for recall scoring"
    }
"""

from __future__ import annotations
import os
import httpx
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_MODEL   = "mistral-small-latest"


# ── Pydantic schemas ──────────────────────────────────────────

class EvalRequest(BaseModel):
    question:     str
    answer:       str
    context:      str
    ground_truth: str = ""   # optional reference answer


class MetricScore(BaseModel):
    score:  float          # 0.0 – 1.0
    reason: str


class EvalResponse(BaseModel):
    faithfulness:      MetricScore
    answer_relevance:  MetricScore
    context_recall:    MetricScore
    context_precision: MetricScore
    overall:           float        # weighted average
    grade:             str          # A / B / C / D / F


# ── LLM judge helper ─────────────────────────────────────────

def _call_mistral(prompt: str) -> str:
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        return "ERROR: No API key"
    try:
        resp = httpx.post(
            MISTRAL_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model":       MISTRAL_MODEL,
                "messages":    [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens":  200,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"ERROR: {e}"


def _parse_score(raw: str) -> tuple[float, str]:
    """Extract SCORE and REASON from judge response. Returns (0.0-1.0, reason)."""
    score  = 0.5
    reason = raw
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("SCORE:"):
            try:
                val   = float(line.replace("SCORE:", "").strip().split()[0])
                score = max(0.0, min(1.0, val / 5.0))   # normalise 1-5 → 0-1
            except Exception:
                pass
        if line.startswith("REASON:"):
            reason = line.replace("REASON:", "").strip()
    return score, reason


# ── Individual metric prompts ─────────────────────────────────

def _faithfulness_prompt(context, question, answer):
    return f"""You are evaluating faithfulness of a RAG answer.
Faithfulness = every factual claim in the answer is directly supported by the context.

CONTEXT: {context[:2500]}
QUESTION: {question}
ANSWER: {answer}

Rate faithfulness 1-5 (5 = fully grounded, 1 = fully hallucinated).
Respond ONLY:
SCORE: <1-5>
REASON: <one sentence>"""


def _relevance_prompt(question, answer):
    return f"""You are evaluating answer relevance.
Answer relevance = the answer directly addresses what the question asks.

QUESTION: {question}
ANSWER: {answer}

Rate relevance 1-5 (5 = perfectly addresses question, 1 = completely off-topic).
Respond ONLY:
SCORE: <1-5>
REASON: <one sentence>"""


def _context_recall_prompt(context, question, ground_truth):
    gt_section = f"\nREFERENCE ANSWER: {ground_truth}" if ground_truth else ""
    return f"""You are evaluating context recall.
Context recall = does the retrieved context contain the information needed to answer correctly?

CONTEXT: {context[:2500]}
QUESTION: {question}{gt_section}

Rate context recall 1-5 (5 = context fully covers the answer, 1 = context is irrelevant).
Respond ONLY:
SCORE: <1-5>
REASON: <one sentence>"""


def _context_precision_prompt(context, question):
    return f"""You are evaluating context precision.
Context precision = what fraction of the retrieved context is actually relevant to the question?

CONTEXT: {context[:2500]}
QUESTION: {question}

Rate context precision 1-5 (5 = all retrieved text is relevant, 1 = mostly irrelevant).
Respond ONLY:
SCORE: <1-5>
REASON: <one sentence>"""


def _grade(score: float) -> str:
    if score >= 0.9: return "A"
    if score >= 0.75: return "B"
    if score >= 0.6: return "C"
    if score >= 0.4: return "D"
    return "F"


# ── FastAPI route ─────────────────────────────────────────────

@router.post("/evaluate", response_model=EvalResponse)
async def evaluate(req: EvalRequest):
    """
    Evaluate a RAG response across 4 metrics using Mistral as judge.
    All scores normalised to 0.0 – 1.0.
    """
    print(f"\n  📐 Evaluating: {req.question[:60]}...")

    # Run all 4 judge calls
    raw_faith   = _call_mistral(_faithfulness_prompt(req.context, req.question, req.answer))
    raw_relev   = _call_mistral(_relevance_prompt(req.question, req.answer))
    raw_recall  = _call_mistral(_context_recall_prompt(req.context, req.question, req.ground_truth))
    raw_prec    = _call_mistral(_context_precision_prompt(req.context, req.question))

    faith_score,  faith_reason  = _parse_score(raw_faith)
    relev_score,  relev_reason  = _parse_score(raw_relev)
    recall_score, recall_reason = _parse_score(raw_recall)
    prec_score,   prec_reason   = _parse_score(raw_prec)

    # Weighted overall — faithfulness matters most
    overall = round(
        0.35 * faith_score +
        0.30 * relev_score +
        0.20 * recall_score +
        0.15 * prec_score,
        3,
    )

    print(f"  📐 Faithfulness={faith_score:.2f} Relevance={relev_score:.2f} "
          f"Recall={recall_score:.2f} Precision={prec_score:.2f} "
          f"Overall={overall:.2f} Grade={_grade(overall)}")

    return EvalResponse(
        faithfulness      = MetricScore(score=round(faith_score, 3),  reason=faith_reason),
        answer_relevance  = MetricScore(score=round(relev_score, 3),  reason=relev_reason),
        context_recall    = MetricScore(score=round(recall_score, 3), reason=recall_reason),
        context_precision = MetricScore(score=round(prec_score, 3),   reason=prec_reason),
        overall           = overall,
        grade             = _grade(overall),
    )


# ── Batch evaluation helper (for golden dataset testing) ──────

def evaluate_batch(golden_set: list[dict]) -> dict:
    """
    Run evaluation over a golden dataset offline.

    Parameters
    ----------
    golden_set : list of dicts, each with keys:
        question, answer, context, ground_truth (optional)

    Returns
    -------
    dict with per-metric averages and per-item results
    """
    import asyncio

    results = []
    for item in golden_set:
        req = EvalRequest(**item)
        # Call the scoring logic directly (no HTTP)
        raw_faith  = _call_mistral(_faithfulness_prompt(req.context, req.question, req.answer))
        raw_relev  = _call_mistral(_relevance_prompt(req.question, req.answer))
        raw_recall = _call_mistral(_context_recall_prompt(req.context, req.question, req.ground_truth))
        raw_prec   = _call_mistral(_context_precision_prompt(req.context, req.question))

        fs, _ = _parse_score(raw_faith)
        rs, _ = _parse_score(raw_relev)
        cs, _ = _parse_score(raw_recall)
        ps, _ = _parse_score(raw_prec)

        results.append({"question": req.question, "faithfulness": fs,
                         "answer_relevance": rs, "context_recall": cs,
                         "context_precision": ps})

    n = len(results) or 1
    return {
        "n":                  len(results),
        "avg_faithfulness":   round(sum(r["faithfulness"]      for r in results) / n, 3),
        "avg_relevance":      round(sum(r["answer_relevance"]  for r in results) / n, 3),
        "avg_recall":         round(sum(r["context_recall"]    for r in results) / n, 3),
        "avg_precision":      round(sum(r["context_precision"] for r in results) / n, 3),
        "results":            results,
    }

import os
import httpx
from dotenv import load_dotenv

load_dotenv()

# ── Mistral API — direct HTTP (no mistralai package needed) ───
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
MISTRAL_MODEL   = "mistral-small-latest"

# ── Judge prompt ──────────────────────────────────────────────
JUDGE_PROMPT = """You are a strict hallucination judge for a RAG system.

Your job is to check if the ANSWER is fully supported by the CONTEXT.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
{answer}

Rate the answer on a scale of 1 to 5:
5 = Fully grounded — every claim in the answer is directly supported by context
4 = Mostly grounded — minor phrasing issues but no false claims
3 = Partially grounded — some claims are supported, some are not
2 = Mostly hallucinated — answer adds information not in context
1 = Fully hallucinated — answer contradicts or ignores the context entirely

Respond in this exact format:
SCORE: <number 1-5>
REASON: <one sentence explanation>
"""

# ── Verdict thresholds ────────────────────────────────────────
def get_verdict(score: int) -> dict:
    if score >= 4:
        return {
            "level":   "safe",
            "emoji":   "✅",
            "label":   "Grounded",
            "color":   "green",
            "message": "Answer is well supported by the document."
        }
    elif score >= 2:
        return {
            "level":   "warning",
            "emoji":   "⚠️",
            "label":   "Partially grounded",
            "color":   "orange",
            "message": "Answer may contain information not fully supported by the document."
        }
    else:
        return {
            "level":   "danger",
            "emoji":   "🚨",
            "label":   "Possible hallucination",
            "color":   "red",
            "message": "Answer appears to contain claims not found in the document."
        }

# ── Main judge function ───────────────────────────────────────
def judge_answer(context: str, question: str, answer: str) -> dict:
    """
    Uses Mistral API directly via httpx to detect hallucinations.
    No mistralai package dependency — pure HTTP call.

    Returns:
    {
      "score":   int (1-5),
      "reason":  str,
      "verdict": dict,
      "error":   str or None
    }
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        print("  ⚠️ MISTRAL_API_KEY not set — judge skipped")
        return {
            "score":   None,
            "reason":  "MISTRAL_API_KEY not found in .env",
            "verdict": None,
            "error":   "No API key"
        }

    prompt = JUDGE_PROMPT.format(
        context=context[:3000],
        question=question,
        answer=answer
    )

    try:
        response = httpx.post(
            MISTRAL_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type":  "application/json",
            },
            json={
                "model":       MISTRAL_MODEL,
                "messages":    [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens":  150,
            },
            timeout=30.0
        )
        response.raise_for_status()
        data = response.json()
        raw  = data["choices"][0]["message"]["content"].strip()
        print(f"\n  🧑‍⚖️ Mistral Judge raw response:\n  {raw}\n")

        # ── Parse score and reason ────────────────────────────
        score  = None
        reason = "No reason provided."

        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("SCORE:"):
                try:
                    score = int(line.replace("SCORE:", "").strip()[0])
                except Exception:
                    score = 3
            if line.startswith("REASON:"):
                reason = line.replace("REASON:", "").strip()

        if score is None:
            score = 3
        score   = max(1, min(5, score))
        verdict = get_verdict(score)

        print(f"  🧑‍⚖️ Score: {score}/5 | {verdict['level']} | {reason}")

        return {
            "score":   score,
            "reason":  reason,
            "verdict": verdict,
            "error":   None
        }

    except httpx.HTTPStatusError as e:
        err = f"Mistral API error: {e.response.status_code} — {e.response.text}"
        print(f"  ⚠️ {err}")
        return {"score": None, "reason": err, "verdict": None, "error": err}

    except Exception as e:
        print(f"  ⚠️ Mistral Judge error: {e}")
        return {"score": None, "reason": str(e), "verdict": None, "error": str(e)}
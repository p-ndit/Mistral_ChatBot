import re

# ── Config ────────────────────────────────────────────────────
MIN_LENGTH   = 5     # minimum characters
MAX_LENGTH   = 500   # maximum characters
MIN_WORDS    = 2     # minimum word count
MAX_REPEAT   = 5     # max same char repeated consecutively (e.g. "aaaaa")
# ─────────────────────────────────────────────────────────────

def validate_query(query: str) -> tuple[bool, str]:
    """
    Validate user query before sending to RAG pipeline.
    Returns: (is_valid: bool, error_message: str)
    """
    q = query.strip()

    # ── 1. Empty check ────────────────────────────────────────
    if not q:
        return False, "❌ Query cannot be empty."

    # ── 2. Minimum length ─────────────────────────────────────
    if len(q) < MIN_LENGTH:
        return False, f"❌ Query too short. Please write at least {MIN_LENGTH} characters."

    # ── 3. Maximum length ─────────────────────────────────────
    if len(q) > MAX_LENGTH:
        return False, f"❌ Query too long. Please keep it under {MAX_LENGTH} characters."

    # ── 4. Minimum word count ─────────────────────────────────
    words = q.split()
    if len(words) < MIN_WORDS:
        return False, "❌ Query too short. Please write a proper question."

    # ── 5. Only numbers ───────────────────────────────────────
    if re.fullmatch(r"[\d\s]+", q):
        return False, "❌ Query cannot be only numbers. Please ask a proper question."

    # ── 6. Only special characters ────────────────────────────
    if re.fullmatch(r"[^a-zA-Z0-9\s]+", q):
        return False, "❌ Query cannot be only special characters."

    # ── 7. Repeated characters (gibberish like "aaaaaaa") ─────
    if re.search(r"(.)\1{" + str(MAX_REPEAT) + r",}", q.lower()):
        return False, "❌ Query looks like gibberish. Please ask a meaningful question."

    # ── 8. Keyboard spam (asdf, qwerty patterns) ──────────────
    spam_patterns = ["asdfgh", "qwerty", "zxcvbn", "aaabbb", "abcdef", "123456"]
    q_lower = q.lower().replace(" ", "")
    for pattern in spam_patterns:
        if pattern in q_lower:
            return False, "❌ Query looks like keyboard spam. Please ask a proper question."

    # ── 9. No alphabets at all ────────────────────────────────
    if not re.search(r"[a-zA-Z]", q):
        return False, "❌ Query must contain some words."

    # ── All checks passed ─────────────────────────────────────
    return True, ""

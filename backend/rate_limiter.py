"""
rate_limiter.py
────────────────────────────────────────────────────────────
Simple in-memory rate limiter for FastAPI using a sliding window.

Limits requests per IP address (or session_id for /ask).
No Redis required — works for single-instance deployments.

Usage in main.py:
    from rate_limiter import RateLimiter, rate_limit_check

    limiter = RateLimiter()

    @app.post("/ask")
    async def ask_question(query: Query, request: Request):
        rate_limit_check(limiter, request, max_requests=20, window_seconds=60)
        ...
"""

from __future__ import annotations
import time
from collections import defaultdict, deque
from fastapi import HTTPException, Request


class RateLimiter:
    """
    Sliding-window rate limiter.
    Stores a deque of request timestamps per key.
    Thread-safe for single-process async apps (no locking needed
    because asyncio is single-threaded).
    """

    def __init__(self):
        # key → deque of UNIX timestamps
        self._windows: dict[str, deque] = defaultdict(deque)

    def is_allowed(
        self,
        key: str,
        max_requests: int = 30,
        window_seconds: int = 60,
    ) -> tuple[bool, int]:
        """
        Check if `key` is within rate limits.

        Returns
        -------
        (allowed: bool, retry_after: int)
            retry_after is seconds to wait if not allowed, else 0
        """
        now = time.time()
        window_start = now - window_seconds
        dq = self._windows[key]

        # Drop timestamps outside the window
        while dq and dq[0] < window_start:
            dq.popleft()

        if len(dq) >= max_requests:
            # How long until the oldest request falls out of window
            retry_after = int(dq[0] - window_start) + 1
            return False, retry_after

        dq.append(now)
        return True, 0

    def reset(self, key: str):
        """Manually clear the window for a key (useful for testing)."""
        self._windows.pop(key, None)

    def stats(self, key: str, window_seconds: int = 60) -> dict:
        """Return current usage stats for a key."""
        now = time.time()
        window_start = now - window_seconds
        dq = self._windows.get(key, deque())
        active = sum(1 for ts in dq if ts >= window_start)
        return {"key": key, "requests_in_window": active}


# ── Module-level singleton ─────────────────────────────────────
_limiter = RateLimiter()


def rate_limit_check(
    request: Request,
    max_requests: int = 30,
    window_seconds: int = 60,
    use_ip: bool = True,
):
    """
    FastAPI dependency / helper — call at the top of any route.
    Raises HTTP 429 if limit exceeded.

    Parameters
    ----------
    request        : FastAPI Request object
    max_requests   : allowed requests per window
    window_seconds : sliding window duration in seconds
    use_ip         : key by IP (True) or skip keying (False)
    """
    if not use_ip:
        return  # rate limiting disabled for this call

    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = _limiter.is_allowed(
        key=client_ip,
        max_requests=max_requests,
        window_seconds=window_seconds,
    )

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail={
                "error":       "Rate limit exceeded",
                "retry_after": retry_after,
                "message":     f"Max {max_requests} requests per {window_seconds}s. "
                               f"Try again in {retry_after}s.",
            },
            headers={"Retry-After": str(retry_after)},
        )

    print(f"  🚦 Rate check [{client_ip}]: "
          f"{_limiter.stats(client_ip)['requests_in_window']}/{max_requests}")


def get_limiter() -> RateLimiter:
    """Return the module-level limiter (for manual use)."""
    return _limiter

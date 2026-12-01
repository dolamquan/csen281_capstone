"""Request guards for the public deployment: a per-IP rate limit on heavy endpoints and an optional admin token.

Rate limit: FFH_RATE_LIMIT requests per minute per client IP on the endpoints that run the model or a plan
(`Depends(heavy)`); 0 turns it off. uvicorn runs with --proxy-headers, so request.client.host is the real client IP
behind Fly's or Render's proxy. The limiter is in memory, which is right for the single-worker server.

Admin token: when FFH_ADMIN_TOKEN is set, endpoints that change saved state (`Depends(require_admin)`) need the
header X-Admin-Token with that value. Unset, they stay open, which suits a local run or a class demo.
"""
import hmac
import logging
import os
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

WINDOW_SECONDS = 60.0
DEFAULT_PER_MINUTE = 60
MAX_CLIENTS = 10_000            # tracked IPs; idle ones are evicted first, so memory stays bounded
ADMIN_HEADER = 'X-Admin-Token'
log = logging.getLogger('far_from_help.limits')


class SlidingWindowLimiter:
    """At most `limit` hits per `window` seconds per key. Thread-safe; `limit` 0 allows everything."""

    def __init__(self, limit: int, window: float = WINDOW_SECONDS, max_keys: int = MAX_CLIENTS,
                 clock=time.monotonic) -> None:
        self.limit, self.window, self.max_keys, self.clock = int(limit), float(window), int(max_keys), clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> float:
        """Record one request for `key`: 0.0 when allowed, else the seconds until the next one is allowed."""
        if self.limit <= 0:
            return 0.0
        now = self.clock()
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                if len(self._hits) >= self.max_keys:
                    self._evict(now)
                hits = self._hits[key] = deque()
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(hits[0] + self.window - now, 0.001)
            hits.append(now)
            return 0.0

    def _evict(self, now: float) -> None:
        """Drop keys with no hit inside the window; if every key is active, drop the oldest half."""
        idle = [k for k, h in self._hits.items() if not h or h[-1] <= now - self.window]
        for k in idle:
            del self._hits[k]
        if len(self._hits) >= self.max_keys:
            oldest = sorted(self._hits, key=lambda k: self._hits[k][-1])[:len(self._hits) // 2]
            for k in oldest:
                del self._hits[k]

    def __len__(self) -> int:
        return len(self._hits)


_limiter = SlidingWindowLimiter(0)          # off until create_app() configures it


def configure(per_minute: int) -> SlidingWindowLimiter:
    """Replace the shared limiter (called by create_app); returns it."""
    global _limiter
    _limiter = SlidingWindowLimiter(max(int(per_minute), 0))
    return _limiter


def limit_from_env(default: int = DEFAULT_PER_MINUTE) -> int:
    raw = os.environ.get('FFH_RATE_LIMIT', '').strip()
    try:
        return max(int(raw), 0) if raw else default
    except ValueError:
        log.warning('FFH_RATE_LIMIT=%r is not a whole number; using %d a minute', raw, default)
        return default


def heavy(request: Request) -> None:
    """Dependency for endpoints that run the model or a plan: 429 once a client passes the per-minute limit."""
    key = request.client.host if request.client else 'unknown'
    wait = _limiter.hit(key)
    if wait:
        raise HTTPException(status_code=429, detail='Too many requests: wait a moment and try again',
                            headers={'Retry-After': str(max(int(wait + 0.999), 1))})


def admin_token() -> str:
    return os.environ.get('FFH_ADMIN_TOKEN', '')


def require_admin(request: Request) -> None:
    """Dependency for endpoints that change saved state: needs X-Admin-Token when FFH_ADMIN_TOKEN is set."""
    expected = admin_token()
    if not expected:
        return
    given = request.headers.get(ADMIN_HEADER, '')
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail='Admin token required to save changes',
                            headers={'WWW-Authenticate': ADMIN_HEADER})


def warn_if_open() -> None:
    """One startup warning when the app looks deployed (FFH_DATA_DIR set) but writes are not protected."""
    if os.environ.get('FFH_DATA_DIR') and not admin_token():
        log.warning('FFH_ADMIN_TOKEN is not set: anyone can save, change or delete scenarios and force a live '
                    'refresh. Set it as a secret to protect them.')

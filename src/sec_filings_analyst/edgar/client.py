"""Filing sources: the real EDGAR HTTP client and the fixture-backed fake.

Both implement the single-method `FilingSource` protocol, so everything
downstream (ticker resolution, index parsing, document download) is tested
against committed fixtures through exactly the same interface the real
client uses.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

import httpx

from sec_filings_analyst.edgar.cache import ResponseCache
from sec_filings_analyst.edgar.ratelimit import RateLimiter

logger = logging.getLogger(__name__)

RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


class FilingSource(Protocol):
    """Anything that can return the bytes behind an EDGAR URL."""

    def fetch(self, url: str, *, refresh: bool = False) -> bytes: ...


class EdgarHttpClient:
    """Rate-limited, cached, retrying HTTP client for SEC EDGAR.

    SEC etiquette baked in:
    - a declared `User-Agent` identifying the operator (required by SEC),
    - request pacing under the 10 req/s fair-access cap,
    - an on-disk cache so re-runs never re-download immutable filings,
    - exponential backoff on 429/5xx instead of hammering the host.
    """

    def __init__(
        self,
        user_agent: str,
        cache: ResponseCache,
        *,
        max_per_second: float = 8.0,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: RateLimiter | None = None,
    ) -> None:
        if not user_agent.strip():
            raise ValueError(
                "EDGAR requires a descriptive User-Agent "
                "(set SFA_EDGAR_USER_AGENT, e.g. 'Jane Analyst jane@example.com')"
            )
        self._cache = cache
        self._limiter = sleep or RateLimiter(max_per_second)
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._client = httpx.Client(
            headers={
                "User-Agent": user_agent,
                "Accept-Encoding": "gzip, deflate",
            },
            timeout=httpx.Timeout(30.0),
            transport=transport,
            follow_redirects=True,
        )

    def fetch(self, url: str, *, refresh: bool = False) -> bytes:
        if not refresh:
            cached = self._cache.get(url)
            if cached is not None:
                logger.debug("cache hit: %s", url)
                return cached
        content = self._fetch_with_retries(url)
        self._cache.put(url, content)
        return content

    def _fetch_with_retries(self, url: str) -> bytes:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            if attempt > 0:
                self._limiter_backoff(attempt)
            self._limiter.acquire()
            try:
                response = self._client.get(url)
            except httpx.TransportError as exc:  # DNS, timeout, conn reset
                last_error = exc
                logger.warning("transport error on %s (attempt %d): %s", url, attempt, exc)
                continue
            if response.status_code == 200:
                return response.content
            if response.status_code in RETRYABLE_STATUSES:
                last_error = httpx.HTTPStatusError(
                    f"status {response.status_code}", request=response.request, response=response
                )
                logger.warning("retryable status %d on %s", response.status_code, url)
                continue
            response.raise_for_status()
        raise RuntimeError(f"EDGAR fetch failed after retries: {url}") from last_error

    def _limiter_backoff(self, attempt: int) -> None:
        # Route backoff through the limiter's injected sleep so tests stay clock-free.
        self._limiter.pause(self._backoff_base * (2 ** (attempt - 1)))

    def close(self) -> None:
        self._client.close()


class FixtureFilingSource:
    """Offline `FilingSource` that serves committed fixture files.

    A `manifest.json` in the fixture directory maps full EDGAR URLs to
    relative file names, so tests and the demo exercise the exact URLs the
    real client would request.
    """

    def __init__(self, fixtures_dir: Path) -> None:
        self._dir = fixtures_dir
        manifest_path = fixtures_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"fixture manifest not found: {manifest_path}")
        raw = json.loads(manifest_path.read_text())
        if not isinstance(raw, dict):
            raise ValueError("fixture manifest must be a JSON object of url -> filename")
        self._manifest: dict[str, str] = {str(k): str(v) for k, v in raw.items()}

    def fetch(self, url: str, *, refresh: bool = False) -> bytes:
        try:
            filename = self._manifest[url]
        except KeyError as exc:
            raise FileNotFoundError(f"no fixture mapped for URL: {url}") from exc
        return (self._dir / filename).read_bytes()

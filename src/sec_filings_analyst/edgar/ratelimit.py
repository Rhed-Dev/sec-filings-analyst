"""Request pacing for SEC EDGAR.

SEC fair-access guidance caps automated traffic at 10 requests/second.
`RateLimiter` enforces a minimum spacing between requests; the clock and
sleep functions are injectable so tests can verify timing with a fake clock
instead of real waits.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class RateLimiter:
    """Minimum-interval pacer: at most `max_per_second` acquisitions/second.

    Thread-safe. `acquire()` blocks (via the injected `sleep`) until the
    caller is allowed to proceed, and returns the time it waited.
    """

    def __init__(
        self,
        max_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_per_second <= 0:
            raise ValueError("max_per_second must be positive")
        self._interval = 1.0 / max_per_second
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    @property
    def interval(self) -> float:
        return self._interval

    def acquire(self) -> float:
        """Block until a request slot is available; return seconds waited."""
        with self._lock:
            now = self._clock()
            wait = max(0.0, self._next_allowed - now)
            # Reserve the next slot relative to when this request actually fires.
            self._next_allowed = max(now, self._next_allowed) + self._interval
        if wait > 0:
            self._sleep(wait)
        return wait

    def pause(self, seconds: float) -> None:
        """Sleep via the injected sleeper (used for retry backoff)."""
        if seconds > 0:
            self._sleep(seconds)

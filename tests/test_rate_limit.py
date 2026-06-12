"""Rate-limiter timing logic against a mocked clock (no real sleeping)."""

from __future__ import annotations

import pytest

from sec_filings_analyst.edgar.ratelimit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make(rps: float) -> tuple[RateLimiter, FakeClock]:
    clock = FakeClock()
    return RateLimiter(rps, clock=clock, sleep=clock.sleep), clock


def test_first_acquire_is_free() -> None:
    limiter, clock = make(10.0)
    assert limiter.acquire() == 0.0
    assert clock.sleeps == []


def test_burst_is_paced_to_the_configured_interval() -> None:
    limiter, clock = make(10.0)
    waits = [limiter.acquire() for _ in range(5)]
    assert waits[0] == 0.0
    # Each subsequent acquisition waits exactly one 100 ms slot.
    assert all(abs(w - 0.1) < 1e-9 for w in waits[1:])
    assert clock.sleeps == pytest.approx([0.1, 0.1, 0.1, 0.1])


def test_no_wait_after_natural_gap() -> None:
    limiter, clock = make(10.0)
    limiter.acquire()
    clock.advance(0.5)  # well past the 100 ms slot
    assert limiter.acquire() == 0.0


def test_ten_requests_span_at_least_900ms_at_10rps() -> None:
    limiter, clock = make(10.0)
    start = clock.now
    for _ in range(10):
        limiter.acquire()
    # 10 requests need 9 inter-request gaps: SEC's 10 req/s cap is honoured.
    assert clock.now - start >= 0.9 - 1e-9


def test_pause_uses_injected_sleep() -> None:
    limiter, clock = make(10.0)
    limiter.pause(1.5)
    limiter.pause(0.0)
    assert clock.sleeps == [1.5]


def test_rejects_nonpositive_rate() -> None:
    with pytest.raises(ValueError, match="positive"):
        RateLimiter(0.0)

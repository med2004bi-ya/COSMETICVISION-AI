"""Tests for the minimum-interval rate limiter."""

from __future__ import annotations

from app.services.rate_limiter import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


def test_first_request_does_not_wait():
    clock = FakeClock()
    limiter = RateLimiter(0.5, clock=clock, sleep=clock.sleep)
    assert limiter.wait() == 0.0
    assert clock.sleeps == []


def test_consecutive_requests_are_spaced_by_min_interval():
    clock = FakeClock()
    limiter = RateLimiter(0.5, clock=clock, sleep=clock.sleep)
    assert limiter.wait() == 0.0
    assert limiter.wait() == 0.5
    assert limiter.wait() == 0.5
    assert clock.sleeps == [0.5, 0.5]
    assert clock.now == 1.0


def test_no_wait_when_enough_time_already_elapsed():
    clock = FakeClock()
    limiter = RateLimiter(0.5, clock=clock, sleep=clock.sleep)
    limiter.wait()  # t=0, next allowed at 0.5
    clock.now = 2.0  # caller spent 2 seconds between requests
    assert limiter.wait() == 0.0
    assert clock.sleeps == []
    # Next allowed is now 2.5
    assert limiter.wait() == 0.5


def test_zero_interval_never_sleeps():
    clock = FakeClock()
    limiter = RateLimiter(0, clock=clock, sleep=clock.sleep)
    limiter.wait()
    limiter.wait()
    assert clock.sleeps == []


def test_reset_clears_previous_timing():
    clock = FakeClock()
    limiter = RateLimiter(1.0, clock=clock, sleep=clock.sleep)
    limiter.wait()
    limiter.reset()
    assert limiter.wait() == 0.0
    assert clock.sleeps == []

"""Thread-safe minimum-interval rate limiter used before each Gemini request."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class RateLimiter:
    """Enforce a minimum delay between the starts of consecutive requests.

    The limiter is clock/sleep injectable so it can be unit-tested without
    real waiting.
    """

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_interval = max(0.0, float(min_interval_seconds))
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed_at: float | None = None

    @property
    def min_interval_seconds(self) -> float:
        return self._min_interval

    def wait(self) -> float:
        """Block until the next request may start. Returns the seconds waited."""
        with self._lock:
            now = self._clock()
            waited = 0.0
            if self._next_allowed_at is not None and now < self._next_allowed_at:
                waited = self._next_allowed_at - now
                self._sleep(waited)
                now = self._clock()
            self._next_allowed_at = now + self._min_interval
            return waited

    def reset(self) -> None:
        """Forget the last request time (mainly for tests)."""
        with self._lock:
            self._next_allowed_at = None

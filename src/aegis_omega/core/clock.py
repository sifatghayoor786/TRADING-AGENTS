"""UTC clock abstraction.

All internal timestamps are UTC. Broker/server time is handled explicitly
via a measured offset — never by guessing the terminal's timezone.
A ``SimClock`` provides deterministic time for tests and backtests.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime


class Clock:
    """Wall clock (UTC) with an explicit broker-time offset in seconds."""

    def __init__(self) -> None:
        self._broker_offset_s: float = 0.0

    def now(self) -> datetime:
        return datetime.now(UTC)

    def ts(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()

    # ---- broker time -------------------------------------------------------

    def set_broker_offset(self, broker_epoch_seconds: float) -> None:
        """Record offset = broker_time - utc_time from an observed server tick."""
        self._broker_offset_s = broker_epoch_seconds - self.ts()

    @property
    def broker_offset_seconds(self) -> float:
        return self._broker_offset_s

    def broker_to_utc(self, broker_epoch_seconds: float) -> float:
        return broker_epoch_seconds - self._broker_offset_s

    def utc_to_broker(self, utc_epoch_seconds: float) -> float:
        return utc_epoch_seconds + self._broker_offset_s

    def clock_drift_alarm(self, observed_broker_epoch: float, tolerance_s: float = 120.0) -> bool:
        """True when the broker clock drifted beyond tolerance vs. our recorded offset."""
        expected = self.utc_to_broker(self.ts())
        return abs(observed_broker_epoch - expected) > tolerance_s


class SimClock(Clock):
    """Deterministic, manually-advanced clock for tests and backtesting."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        super().__init__()
        self._t = start
        self._mono = 0.0

    def now(self) -> datetime:
        return datetime.fromtimestamp(self._t, UTC)

    def ts(self) -> float:
        return self._t

    def monotonic(self) -> float:
        return self._mono

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("SimClock cannot move backwards")
        self._t += seconds
        self._mono += seconds

    def set(self, epoch_seconds: float) -> None:
        if epoch_seconds < self._t:
            raise ValueError("SimClock cannot move backwards")
        self._mono += epoch_seconds - self._t
        self._t = epoch_seconds

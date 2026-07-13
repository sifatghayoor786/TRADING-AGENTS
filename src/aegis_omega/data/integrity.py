"""Market Data Integrity Agent.

Every tick and bar passes through here before any strategy may see it.
Invalid data is rejected with a machine-readable reason and counted; a
symbol whose feed degrades is flagged stale so the risk layer can block
trading on it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..core.agent import AgentBase
from ..messages.schemas import BarMsg, TickMsg
from .bars import TIMEFRAME_SECONDS


@dataclass
class IntegrityVerdict:
    ok: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class FeedHealth:
    last_tick_ts: float = 0.0
    last_bar_ts: dict[str, int] = field(default_factory=dict)
    rejected_ticks: int = 0
    rejected_bars: int = 0
    accepted_ticks: int = 0
    accepted_bars: int = 0
    spread_samples: list[float] = field(default_factory=list)


class DataIntegrityAgent(AgentBase):
    kind = "data"
    name = "integrity"
    version = "1.2.0"
    purpose = "Validate every tick and bar; quarantine stale or impossible market data."

    def __init__(
        self,
        stale_tick_seconds: float = 30.0,
        abnormal_spread_multiple: float = 6.0,
        max_clock_skew_seconds: float = 300.0,
        **kw,
    ) -> None:
        super().__init__(**kw)
        self.stale_tick_seconds = stale_tick_seconds
        self.abnormal_spread_multiple = abnormal_spread_multiple
        self.max_clock_skew_seconds = max_clock_skew_seconds
        self._health: dict[str, FeedHealth] = {}
        self._last_mid: dict[str, float] = {}

    def feed_health(self, symbol: str) -> FeedHealth:
        return self._health.setdefault(symbol, FeedHealth())

    # ------------------------------------------------------------------ #
    # Tick validation                                                     #
    # ------------------------------------------------------------------ #

    def validate_tick(self, tick: TickMsg, now_utc: float | None = None) -> IntegrityVerdict:
        t0 = time.monotonic()
        now = now_utc if now_utc is not None else self.clock.ts()
        h = self.feed_health(tick.symbol)
        reasons: list[str] = []

        if tick.bid <= 0 or tick.ask <= 0:
            reasons.append("non_positive_quote")
        if tick.ask < tick.bid:
            reasons.append("crossed_quote")
        if tick.ts_utc < h.last_tick_ts:
            reasons.append("timestamp_disorder")
        if tick.ts_utc > now + self.max_clock_skew_seconds:
            reasons.append("clock_drift_future_timestamp")

        # Spread sanity vs. rolling median
        spread = tick.ask - tick.bid
        if h.spread_samples:
            med = sorted(h.spread_samples)[len(h.spread_samples) // 2]
            if med > 0 and spread > med * self.abnormal_spread_multiple:
                reasons.append("abnormal_spread")

        # Impossible jump: > 5% mid move tick-to-tick on FX/metals
        last_mid = self._last_mid.get(tick.symbol)
        if last_mid is not None and last_mid > 0:
            if abs(tick.mid - last_mid) / last_mid > 0.05:
                reasons.append("impossible_price_jump")

        if reasons:
            h.rejected_ticks += 1
            self.observe_latency(t0)
            return IntegrityVerdict(False, reasons)

        h.accepted_ticks += 1
        h.last_tick_ts = tick.ts_utc
        self._last_mid[tick.symbol] = tick.mid
        h.spread_samples.append(spread)
        if len(h.spread_samples) > 500:
            del h.spread_samples[:250]
        self.mark_success()
        self.observe_latency(t0)
        return IntegrityVerdict(True)

    # ------------------------------------------------------------------ #
    # Bar validation                                                      #
    # ------------------------------------------------------------------ #

    def validate_bar(self, bar: BarMsg, prev: BarMsg | None = None) -> IntegrityVerdict:
        t0 = time.monotonic()
        h = self.feed_health(bar.symbol)
        reasons: list[str] = []

        if not (bar.low <= bar.open <= bar.high and bar.low <= bar.close <= bar.high):
            reasons.append("impossible_ohlc")
        if bar.high < bar.low:
            reasons.append("high_below_low")
        if bar.tick_volume < 0:
            reasons.append("negative_volume")

        tf_seconds = TIMEFRAME_SECONDS.get(bar.timeframe)
        if tf_seconds and bar.ts_open % tf_seconds != 0 and bar.timeframe != "D1":
            reasons.append("misaligned_bar_open")

        last_ts = h.last_bar_ts.get(bar.timeframe)
        if last_ts is not None and tf_seconds:
            if bar.ts_open == last_ts:
                reasons.append("duplicate_bar")
            elif bar.ts_open < last_ts:
                reasons.append("timestamp_disorder")
            elif bar.ts_open - last_ts > tf_seconds:
                gap_bars = (bar.ts_open - last_ts) // tf_seconds - 1
                # Weekend/session gaps are legitimate; only flag intra-session gaps.
                if gap_bars > 0 and not self._is_weekend_gap(last_ts, bar.ts_open):
                    reasons.append(f"missing_bars:{gap_bars}")

        if reasons:
            h.rejected_bars += 1
            self.observe_latency(t0)
            return IntegrityVerdict(False, reasons)

        h.accepted_bars += 1
        h.last_bar_ts[bar.timeframe] = bar.ts_open
        self.mark_success()
        self.observe_latency(t0)
        return IntegrityVerdict(True)

    @staticmethod
    def _is_weekend_gap(prev_ts: int, cur_ts: int) -> bool:
        """A gap spanning Saturday (UTC weekday 5) is a normal market closure."""
        for ts in (prev_ts, cur_ts):
            _ = ts
        import datetime as _dt
        prev_day = _dt.datetime.fromtimestamp(prev_ts, _dt.UTC).weekday()
        cur_day = _dt.datetime.fromtimestamp(cur_ts, _dt.UTC).weekday()
        span_days = (cur_ts - prev_ts) / 86400
        return (prev_day == 4 and cur_day in (6, 0)) or span_days >= 1.5

    # ------------------------------------------------------------------ #
    # Staleness                                                           #
    # ------------------------------------------------------------------ #

    def is_stale(self, symbol: str, now_utc: float | None = None) -> bool:
        now = now_utc if now_utc is not None else self.clock.ts()
        h = self.feed_health(symbol)
        if h.last_tick_ts == 0.0:
            return True
        return (now - h.last_tick_ts) > self.stale_tick_seconds

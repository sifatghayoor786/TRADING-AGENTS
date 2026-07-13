"""Objective level extraction: ranges, premium/discount, liquidity pools,
session/day/week levels, fair-value gaps and equal highs/lows."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np


@dataclass
class RangeInfo:
    high: float
    low: float
    equilibrium: float
    in_premium: bool          # price above equilibrium
    width_atr: float


@dataclass
class LevelSet:
    range_: RangeInfo | None = None
    prev_day_high: float | None = None
    prev_day_low: float | None = None
    prev_week_high: float | None = None
    prev_week_low: float | None = None
    session_high: float | None = None
    session_low: float | None = None
    opening_range_high: float | None = None
    opening_range_low: float | None = None
    equal_highs: bool = False
    equal_lows: bool = False
    fvg_above: tuple[float, float] | None = None
    fvg_below: tuple[float, float] | None = None
    liquidity_above: list[float] = field(default_factory=list)
    liquidity_below: list[float] = field(default_factory=list)


def detect_range(h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: float, lookback: int = 50) -> RangeInfo:
    look_h = h[-lookback:]
    look_l = l[-lookback:]
    hi, lo = float(np.max(look_h)), float(np.min(look_l))
    eq = (hi + lo) / 2.0
    return RangeInfo(
        high=hi, low=lo, equilibrium=eq,
        in_premium=bool(c[-1] > eq),
        width_atr=(hi - lo) / atr if atr > 0 else 0.0,
    )


def detect_equal_levels(values: np.ndarray, tolerance: float, min_count: int = 2,
                        lookback: int = 30) -> bool:
    """Equal highs/lows: >= min_count extremes within tolerance of each other."""
    v = values[-lookback:]
    if len(v) < min_count:
        return False
    ext = float(np.max(v)) if True else 0.0
    near = np.abs(v - ext) <= tolerance
    return int(near.sum()) >= min_count


def detect_fvg(h: np.ndarray, l: np.ndarray, lookback: int = 30) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Three-bar fair-value gaps. Bullish FVG: low[i] > high[i-2]
    (gap below price); bearish FVG: high[i] < low[i-2] (gap above price).
    Returns most recent unfilled (below, above) gaps."""
    n = len(h)
    below = above = None
    start = max(2, n - lookback)
    for i in range(start, n):
        if l[i] > h[i - 2]:
            gap = (float(h[i - 2]), float(l[i]))
            if not np.any(l[i:] <= gap[0]):     # unfilled
                below = gap
        if h[i] < l[i - 2]:
            gap = (float(h[i]), float(l[i - 2]))
            if not np.any(h[i:] >= gap[1]):
                above = gap
    return below, above


def _day_key(ts: int) -> tuple[int, int, int]:
    d = datetime.fromtimestamp(ts, UTC)
    return d.year, d.month, d.day


def _week_key(ts: int) -> tuple[int, int]:
    d = datetime.fromtimestamp(ts, UTC).isocalendar()
    return d.year, d.week


def daily_weekly_levels(time_s: np.ndarray, h: np.ndarray, l: np.ndarray) -> dict[str, float | None]:
    """Previous-day and previous-week high/low from an intraday series."""
    out: dict[str, float | None] = {
        "prev_day_high": None, "prev_day_low": None,
        "prev_week_high": None, "prev_week_low": None,
    }
    if len(time_s) == 0:
        return out
    cur_day = _day_key(int(time_s[-1]))
    cur_week = _week_key(int(time_s[-1]))
    day_mask = np.array([_day_key(int(t)) for t in time_s], dtype=object)
    days = [tuple(x) for x in day_mask]
    prev_days = [i for i, d in enumerate(days) if d != cur_day]
    if prev_days:
        last_prev_day = days[prev_days[-1]]
        idx = [i for i, d in enumerate(days) if d == last_prev_day]
        out["prev_day_high"] = float(np.max(h[idx]))
        out["prev_day_low"] = float(np.min(l[idx]))
    weeks = [_week_key(int(t)) for t in time_s]
    prev_weeks = [i for i, w in enumerate(weeks) if w != cur_week]
    if prev_weeks:
        last_prev_week = weeks[prev_weeks[-1]]
        idx = [i for i, w in enumerate(weeks) if w == last_prev_week]
        out["prev_week_high"] = float(np.max(h[idx]))
        out["prev_week_low"] = float(np.min(l[idx]))
    return out


def build_levels(time_s: np.ndarray, o: np.ndarray, h: np.ndarray, l: np.ndarray,
                 c: np.ndarray, atr: float, point: float,
                 session_start_ts: int | None = None,
                 opening_range_bars: int = 15) -> LevelSet:
    ls = LevelSet()
    ls.range_ = detect_range(h, l, c, atr)
    dw = daily_weekly_levels(time_s, h, l)
    ls.prev_day_high = dw["prev_day_high"]
    ls.prev_day_low = dw["prev_day_low"]
    ls.prev_week_high = dw["prev_week_high"]
    ls.prev_week_low = dw["prev_week_low"]

    tol = max(2 * point, 0.1 * atr)
    hi_win = h[-30:]
    lo_win = l[-30:]
    ls.equal_highs = bool(np.sum(np.abs(hi_win - np.max(hi_win)) <= tol) >= 2)
    ls.equal_lows = bool(np.sum(np.abs(lo_win - np.min(lo_win)) <= tol) >= 2)

    ls.fvg_below, ls.fvg_above = detect_fvg(h, l)

    if session_start_ts is not None:
        mask = time_s >= session_start_ts
        if np.any(mask):
            ls.session_high = float(np.max(h[mask]))
            ls.session_low = float(np.min(l[mask]))
            first = np.flatnonzero(mask)[:opening_range_bars]
            if len(first) > 0:
                ls.opening_range_high = float(np.max(h[first]))
                ls.opening_range_low = float(np.min(l[first]))

    # Liquidity pools: clustered extremes + prior day/week levels
    px = float(c[-1])
    candidates_above = [x for x in (ls.prev_day_high, ls.prev_week_high, ls.session_high,
                                    float(np.max(hi_win))) if x is not None and x > px]
    candidates_below = [x for x in (ls.prev_day_low, ls.prev_week_low, ls.session_low,
                                    float(np.min(lo_win))) if x is not None and x < px]
    ls.liquidity_above = sorted(set(round(x, 8) for x in candidates_above))
    ls.liquidity_below = sorted(set(round(x, 8) for x in candidates_below), reverse=True)
    return ls

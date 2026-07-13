"""Deterministic synthetic market data generator.

Used ONLY for engine validation, adapter tests and research plumbing —
never as a source of performance claims. Every generated series is
seeded, labeled SYNTHETIC and reproducible. The generator produces
regime-switching OHLC paths (trend / range / volatility-expansion
segments) so structure, regime and strategy code paths are all exercised.
"""

from __future__ import annotations

import math
import random

from ..messages.schemas import BarMsg


def synthetic_m1(
    symbol: str = "EURUSD",
    n: int = 2000,
    start_ts: int = 1_700_000_040,   # aligned to 60s
    start_price: float = 1.1000,
    seed: int = 7,
    base_vol: float = 0.00008,
    regime_len: int = 240,
) -> list[BarMsg]:
    """Regime-switching random walk with realistic candle geometry."""
    rng = random.Random(seed)
    start_ts -= start_ts % 60
    bars: list[BarMsg] = []
    price = start_price
    regimes = ["trend_up", "range", "trend_down", "expansion", "range"]
    for i in range(n):
        regime = regimes[(i // regime_len) % len(regimes)]
        vol = base_vol
        drift = 0.0
        if regime == "trend_up":
            drift = base_vol * 0.45
        elif regime == "trend_down":
            drift = -base_vol * 0.45
        elif regime == "expansion":
            vol = base_vol * 2.8
        elif regime == "range":
            # mean-revert to segment anchor
            anchor = start_price if not bars else bars[(i // regime_len) * regime_len - 1].close if i >= regime_len else start_price
            drift = (anchor - price) * 0.02

        o = price
        ret = rng.gauss(drift, vol)
        c = o + ret
        wick_scale = vol * abs(rng.gauss(0, 1.2))
        h = max(o, c) + wick_scale * rng.random()
        l = min(o, c) - wick_scale * rng.random()
        # occasional sweep candle in ranges
        if regime == "range" and rng.random() < 0.03:
            if rng.random() < 0.5:
                h += vol * 3
            else:
                l -= vol * 3
        digits = 5
        o, h, l, c = (round(x, digits) for x in (o, h, l, c))
        h = max(h, o, c)
        l = min(l, o, c)
        bars.append(BarMsg(
            symbol=symbol, timeframe="M1", ts_open=start_ts + i * 60,
            open=o, high=h, low=l, close=c,
            tick_volume=float(max(1, int(60 * (1 + 3 * abs(ret) / max(vol, 1e-12))))),
            spread_points=8.0 + (6.0 if regime == "expansion" else 0.0),
        ))
        price = c
    return bars


def trending_m1(symbol: str = "EURUSD", n: int = 600, direction: int = 1,
                start_ts: int = 1_700_000_040, start_price: float = 1.1000,
                seed: int = 11, slope: float = 0.00006, vol: float = 0.00005) -> list[BarMsg]:
    """A clean directional series with orderly pullbacks — for strategy tests."""
    rng = random.Random(seed)
    start_ts -= start_ts % 60
    bars: list[BarMsg] = []
    price = start_price
    for i in range(n):
        # pullback every ~20 bars, 5 bars long
        in_pullback = (i % 20) >= 15
        drift = -direction * slope * 0.7 if in_pullback else direction * slope
        o = price
        c = o + drift + rng.gauss(0, vol * 0.6)
        h = max(o, c) + abs(rng.gauss(0, vol * 0.5))
        l = min(o, c) - abs(rng.gauss(0, vol * 0.5))
        o, h, l, c = (round(x, 5) for x in (o, h, l, c))
        h = max(h, o, c)
        l = min(l, o, c)
        bars.append(BarMsg(symbol=symbol, timeframe="M1", ts_open=start_ts + i * 60,
                           open=o, high=h, low=l, close=c, tick_volume=50.0, spread_points=8.0))
        price = c
    return bars

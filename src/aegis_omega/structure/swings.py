"""Swing detection, break of structure and change of character.

A swing high at index i requires ``k`` lower highs strictly on each side
(confirmed only after k subsequent bars exist — no repainting). BOS and
CHOCH are then defined objectively on the confirmed swing series.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Swing:
    index: int
    price: float
    kind: str            # "high" | "low"
    confirmed_at: int    # bar index where the swing became known


@dataclass
class StructureState:
    swings: list[Swing] = field(default_factory=list)
    trend_direction: int = 0       # +1 HH/HL, -1 LH/LL, 0 undefined
    last_bos_direction: int = 0
    last_bos_index: int = -1
    choch: bool = False
    choch_index: int = -1
    swing_high: float | None = None
    swing_low: float | None = None
    trend_maturity: float = 0.0    # 0..1 by consecutive impulse legs


def find_swings(h: np.ndarray, l: np.ndarray, k: int = 3) -> list[Swing]:
    n = len(h)
    swings: list[Swing] = []
    for i in range(k, n - k):
        window_h = h[i - k : i + k + 1]
        if h[i] == window_h.max() and (window_h.argmax() == k):
            swings.append(Swing(i, float(h[i]), "high", confirmed_at=i + k))
        window_l = l[i - k : i + k + 1]
        if l[i] == window_l.min() and (window_l.argmin() == k):
            swings.append(Swing(i, float(l[i]), "low", confirmed_at=i + k))
    swings.sort(key=lambda s: s.index)
    return swings


def analyze_structure(h: np.ndarray, l: np.ndarray, c: np.ndarray, k: int = 3) -> StructureState:
    state = StructureState()
    swings = find_swings(h, l, k)
    state.swings = swings
    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]
    if highs:
        state.swing_high = highs[-1].price
    if lows:
        state.swing_low = lows[-1].price
    if len(highs) < 2 or len(lows) < 2:
        return state

    hh = highs[-1].price > highs[-2].price
    hl = lows[-1].price > lows[-2].price
    lh = highs[-1].price < highs[-2].price
    ll = lows[-1].price < lows[-2].price

    if hh and hl:
        state.trend_direction = 1
    elif lh and ll:
        state.trend_direction = -1

    # BOS: close beyond the most recent confirmed swing in trend direction.
    n = len(c)
    last_close = c[n - 1]
    if highs and last_close > highs[-1].price:
        state.last_bos_direction = 1
        state.last_bos_index = n - 1
    elif lows and last_close < lows[-1].price:
        state.last_bos_direction = -1
        state.last_bos_index = n - 1

    # CHOCH: a BOS against the prevailing swing trend.
    if state.trend_direction != 0 and state.last_bos_direction != 0:
        if state.last_bos_direction == -state.trend_direction:
            state.choch = True
            state.choch_index = state.last_bos_index

    # Trend maturity: count consecutive same-direction swing legs (cap 6).
    legs = 0
    if state.trend_direction != 0:
        seq = highs if state.trend_direction == 1 else lows
        cmp = (lambda a, b: a > b) if state.trend_direction == 1 else (lambda a, b: a < b)
        for i in range(len(seq) - 1, 0, -1):
            if cmp(seq[i].price, seq[i - 1].price):
                legs += 1
            else:
                break
    state.trend_maturity = min(legs / 6.0, 1.0)
    return state

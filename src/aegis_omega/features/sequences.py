"""Candle-sequence recognition with objective, testable definitions.

Sequences — not isolated candle names — drive strategy logic. Every
pattern below is a deterministic function of the anatomy snapshot and
recent OHLC, with thresholds exposed as parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .anatomy import AnatomySnapshot


@dataclass
class SequenceFlags:
    impulse: bool = False
    impulse_direction: int = 0
    correction: bool = False
    absorption_proxy: bool = False
    exhaustion: bool = False
    failed_continuation: bool = False
    sweep_and_reclaim: bool = False
    sweep_direction: int = 0            # +1 swept lows then reclaimed (bullish)
    breakout_acceptance: bool = False
    breakout_rejection: bool = False
    compression_breakout: bool = False
    momentum_decay: bool = False
    price_rejection: bool = False
    micro_pullback: bool = False
    trend_bar_sequence: int = 0         # signed count of consecutive trend bars
    range_bar_sequence: int = 0
    notes: list[str] = field(default_factory=list)


def detect_sequences(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
    anatomy: AnatomySnapshot,
    impulse_bars: int = 3,
    impulse_displacement: float = 0.5,
    trend_body_min: float = 0.55,
    lookback: int = 20,
) -> SequenceFlags:
    n = len(c)
    flags = SequenceFlags()
    if n < max(impulse_bars + 2, 10):
        return flags

    a = anatomy
    d = a.direction

    # ---- trend-bar / range-bar sequences ---------------------------------
    run = 0
    for i in range(n - 1, -1, -1):
        if a.body_to_range[i] >= trend_body_min and d[i] == d[n - 1] and d[i] != 0:
            run += 1
        else:
            break
    flags.trend_bar_sequence = int(run * (d[n - 1] if d[n - 1] != 0 else 0))

    rrun = 0
    for i in range(n - 1, -1, -1):
        if a.body_to_range[i] < 0.4 and a.overlap[i] > 0.5:
            rrun += 1
        else:
            break
    flags.range_bar_sequence = rrun

    # ---- impulse: consecutive same-direction displacement bars -----------
    window = slice(n - impulse_bars, n)
    same_dir = np.all(d[window] == d[n - 1]) and d[n - 1] != 0
    displaced = np.mean(a.displacement_score[window]) >= impulse_displacement
    efficient = a.directional_efficiency[n - 1] >= 0.6
    if same_dir and displaced and efficient:
        flags.impulse = True
        flags.impulse_direction = int(d[n - 1])

    # ---- correction: shallow counter-move after an impulse ----------------
    if not flags.impulse and n >= impulse_bars + 4:
        prior = slice(n - impulse_bars - 4, n - 4)
        prior_dir = np.sign(np.sum(d[prior]))
        if prior_dir != 0 and np.mean(a.displacement_score[prior]) >= impulse_displacement:
            recent = slice(n - 3, n)
            counter = np.sum(d[recent]) * prior_dir <= 0
            small = np.mean(a.body[recent]) < 0.6 * np.mean(a.body[prior])
            if counter and small:
                flags.correction = True

    # ---- absorption proxy: high relative volume, tiny net progress --------
    if a.relative_volume[n - 1] > 1.8 and a.body_to_range[n - 1] < 0.3:
        flags.absorption_proxy = True

    # ---- exhaustion: extreme range + extreme wick against move ------------
    if a.range_percentile[n - 1] > 90 and a.rejection_score[n - 1] > 0.45:
        flags.exhaustion = True

    # ---- price rejection ---------------------------------------------------
    if a.rejection_score[n - 1] > 0.6 and a.range_percentile[n - 1] > 60:
        flags.price_rejection = True

    # ---- sweep and reclaim -------------------------------------------------
    look = slice(max(0, n - lookback - 1), n - 1)
    prior_low = float(np.min(l[look])) if n > lookback else float(np.min(l[:n-1]))
    prior_high = float(np.max(h[look])) if n > lookback else float(np.max(h[:n-1]))
    last_l, last_h, last_c = l[n - 1], h[n - 1], c[n - 1]
    if last_l < prior_low and last_c > prior_low and a.lower_wick_ratio[n - 1] > 0.5:
        flags.sweep_and_reclaim = True
        flags.sweep_direction = 1
    elif last_h > prior_high and last_c < prior_high and a.upper_wick_ratio[n - 1] > 0.5:
        flags.sweep_and_reclaim = True
        flags.sweep_direction = -1

    # ---- breakout acceptance / rejection ----------------------------------
    if n > lookback + 3:
        box = slice(n - lookback - 3, n - 3)
        box_high, box_low = float(np.max(h[box])), float(np.min(l[box]))
        recent_c = c[n - 3 : n]
        if np.all(recent_c > box_high) and a.body_to_range[n - 1] > 0.4:
            flags.breakout_acceptance = True
        elif np.all(recent_c < box_low) and a.body_to_range[n - 1] > 0.4:
            flags.breakout_acceptance = True
        elif (h[n - 2] > box_high and c[n - 1] < box_high) or (l[n - 2] < box_low and c[n - 1] > box_low):
            flags.breakout_rejection = True

    # ---- compression breakout ----------------------------------------------
    comp_window = a.compression_score[max(0, n - 8) : n - 1]
    if len(comp_window) and np.mean(comp_window) > 0.35 and a.expansion_score[n - 1] > 0.8:
        flags.compression_breakout = True

    # ---- momentum decay: shrinking bodies in trend direction ---------------
    if abs(flags.trend_bar_sequence) >= 2 or flags.impulse:
        b = a.body[n - 4 : n]
        if len(b) == 4 and b[3] < b[2] < b[1]:
            flags.momentum_decay = True

    # ---- failed continuation: breakout bar immediately negated -------------
    if n >= 3:
        if d[n - 2] != 0 and d[n - 1] == -d[n - 2]:
            if a.displacement_score[n - 2] > 0.5 and c[n - 1] < o[n - 2] if d[n - 2] > 0 else c[n - 1] > o[n - 2]:
                flags.failed_continuation = True

    # ---- micro pullback: 1-2 small counter bars inside a trend run ---------
    if n >= 6:
        base = slice(n - 6, n - 2)
        base_dir = np.sign(np.sum(d[base]))
        if base_dir != 0 and np.mean(a.body_to_range[base]) > 0.5:
            tail = slice(n - 2, n)
            if np.all(d[tail] * base_dir <= 0) and np.mean(a.body[tail]) < 0.5 * np.mean(a.body[base]):
                flags.micro_pullback = True

    return flags

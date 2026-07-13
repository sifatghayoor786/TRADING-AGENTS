"""Feature and label factories for the ML pipeline.

Features are versioned: FEATURE_VERSION changes whenever the feature
definition changes, so every registered model records exactly which
feature build it was trained on. All features at index i use only data
up to and including bar i; labels use only future bars — the no-lookahead
test suite enforces both properties.
"""

from __future__ import annotations

import numpy as np

from ..features.anatomy import CandleAnatomyAgent

FEATURE_VERSION = "fv1"

FEATURE_NAMES = [
    "body_to_range", "upper_wick_ratio", "lower_wick_ratio", "close_location",
    "directional_efficiency", "expansion_score", "compression_score",
    "rejection_score", "displacement_score", "overlap", "relative_volume",
    "range_percentile", "ret_1", "ret_5", "ret_20", "atr_ratio",
]


def build_features(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                   v: np.ndarray | None = None) -> np.ndarray:
    """(n, len(FEATURE_NAMES)) matrix; row i observes bars <= i only."""
    a = CandleAnatomyAgent().compute(o, h, l, c, v)
    n = len(c)
    ret_1 = np.zeros(n)
    ret_1[1:] = np.diff(c) / c[:-1]
    ret_5 = np.zeros(n)
    ret_5[5:] = (c[5:] - c[:-5]) / c[:-5]
    ret_20 = np.zeros(n)
    ret_20[20:] = (c[20:] - c[:-20]) / c[:-20]
    atr_base = np.concatenate((a.atr[:1], a.atr[:-1]))
    atr_ratio = np.where(atr_base > 0, a.atr / atr_base, 1.0)

    X = np.column_stack([
        a.body_to_range, a.upper_wick_ratio, a.lower_wick_ratio, a.close_location,
        a.directional_efficiency, a.expansion_score, a.compression_score,
        a.rejection_score, a.displacement_score, a.overlap, a.relative_volume,
        a.range_percentile / 100.0, ret_1 * 1e4, ret_5 * 1e4, ret_20 * 1e4, atr_ratio,
    ])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def label_direction(c: np.ndarray, horizon: int = 10, cost_frac: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Binary label: does close rise over the next ``horizon`` bars by more
    than the cost? Returns (labels, valid_mask); rows whose horizon extends
    past the data end are masked out, never zero-filled."""
    n = len(c)
    y = np.zeros(n)
    valid = np.zeros(n, dtype=bool)
    fwd = np.zeros(n)
    fwd[: n - horizon] = (c[horizon:] - c[:-horizon]) / c[:-horizon]
    y[: n - horizon] = (fwd[: n - horizon] > cost_frac).astype(float)
    valid[: n - horizon] = True
    return y, valid


def label_triple_barrier(c: np.ndarray, h: np.ndarray, l: np.ndarray, atr: np.ndarray,
                         up_mult: float = 1.5, dn_mult: float = 1.0,
                         max_bars: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Triple-barrier label: +1 if the upper barrier (entry + up_mult*ATR)
    is touched before the lower one within max_bars, else 0. Vertical
    barrier resolves by sign of the net move."""
    n = len(c)
    y = np.zeros(n)
    valid = np.zeros(n, dtype=bool)
    for i in range(n - 1):
        up = c[i] + up_mult * atr[i]
        dn = c[i] - dn_mult * atr[i]
        end = min(i + max_bars, n - 1)
        if end <= i:
            continue
        outcome = None
        for j in range(i + 1, end + 1):
            if h[j] >= up and l[j] <= dn:
                outcome = 0.0        # both touched same bar: conservative loss
                break
            if h[j] >= up:
                outcome = 1.0
                break
            if l[j] <= dn:
                outcome = 0.0
                break
        if outcome is None:
            if end == n - 1 and end - i < max_bars:
                continue             # unresolved at data end: exclude
            outcome = 1.0 if c[end] > c[i] else 0.0
        y[i] = outcome
        valid[i] = True
    return y, valid

"""Candle Anatomy Agent — mathematical interpretation of each candle.

All metrics are pure functions of the OHLCV arrays; nothing here looks
forward. Vectorized with numpy so a 2000-bar window computes in
microseconds per symbol/timeframe.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.agent import AgentBase


@dataclass
class AnatomySnapshot:
    """Per-bar candle metrics for the latest window (index -1 = current bar)."""

    body: np.ndarray                 # |close - open|
    range_: np.ndarray               # high - low
    true_range: np.ndarray
    upper_wick: np.ndarray
    lower_wick: np.ndarray
    body_to_range: np.ndarray        # 0..1
    upper_wick_ratio: np.ndarray
    lower_wick_ratio: np.ndarray
    close_location: np.ndarray       # 0 = at low, 1 = at high
    direction: np.ndarray            # +1 / -1 / 0
    directional_efficiency: np.ndarray  # net move / path length over k bars
    expansion_score: np.ndarray      # range vs ATR percentile-style z
    compression_score: np.ndarray
    rejection_score: np.ndarray      # dominant wick against close direction
    displacement_score: np.ndarray   # body vs recent bodies
    overlap: np.ndarray              # overlap with prior bar range, 0..1
    gap: np.ndarray                  # open vs prior close in ATR units
    relative_volume: np.ndarray
    atr: np.ndarray
    range_percentile: np.ndarray     # rolling percentile of range

    @property
    def n(self) -> int:
        return len(self.body)

    def last(self) -> dict[str, float]:
        return {
            k: float(getattr(self, k)[-1])
            for k in (
                "body", "range_", "true_range", "upper_wick", "lower_wick",
                "body_to_range", "upper_wick_ratio", "lower_wick_ratio",
                "close_location", "direction", "directional_efficiency",
                "expansion_score", "compression_score", "rejection_score",
                "displacement_score", "overlap", "gap", "relative_volume",
                "atr", "range_percentile",
            )
        }


def _rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    csum = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    for i in range(len(x)):
        lo = max(0, i - window + 1)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def _rolling_percentile_of_last(x: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        lo = max(0, i - window + 1)
        win = x[lo : i + 1]
        out[i] = (win <= x[i]).mean() * 100.0
    return out


class CandleAnatomyAgent(AgentBase):
    kind = "features"
    name = "candle_anatomy"
    version = "1.3.0"
    purpose = "Compute structural/statistical candle metrics with no lookahead."

    def __init__(self, atr_window: int = 14, vol_window: int = 20,
                 efficiency_window: int = 10, percentile_window: int = 100, **kw) -> None:
        super().__init__(**kw)
        self.atr_window = atr_window
        self.vol_window = vol_window
        self.efficiency_window = efficiency_window
        self.percentile_window = percentile_window

    def compute(self, o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
                v: np.ndarray | None = None) -> AnatomySnapshot:
        n = len(o)
        if n == 0:
            raise ValueError("empty series")
        v = v if v is not None else np.ones(n)

        body = np.abs(c - o)
        rng = h - l
        safe_rng = np.where(rng > 0, rng, np.nan)

        prev_c = np.concatenate(([c[0]], c[:-1]))
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        atr = _rolling_mean(tr, self.atr_window)
        safe_atr = np.where(atr > 0, atr, np.nan)

        upper_wick = h - np.maximum(o, c)
        lower_wick = np.minimum(o, c) - l
        body_to_range = np.nan_to_num(body / safe_rng)
        uw_ratio = np.nan_to_num(upper_wick / safe_rng)
        lw_ratio = np.nan_to_num(lower_wick / safe_rng)
        close_loc = np.nan_to_num((c - l) / safe_rng, nan=0.5)
        direction = np.sign(c - o)

        # Directional efficiency over k bars: |net| / sum(|bar-to-bar moves|)
        k = self.efficiency_window
        eff = np.zeros(n)
        moves = np.abs(np.diff(c, prepend=c[0]))
        cmoves = np.cumsum(moves)
        for i in range(n):
            lo = max(0, i - k + 1)
            path = cmoves[i] - (cmoves[lo - 1] if lo > 0 else 0.0)
            net = abs(c[i] - c[lo])
            eff[i] = net / path if path > 0 else 0.0

        expansion = np.nan_to_num(rng / safe_atr) - 1.0
        compression = np.clip(1.0 - np.nan_to_num(rng / safe_atr), 0.0, 1.0)

        # Rejection: dominant wick opposite the close side of the bar
        rejection = np.where(close_loc >= 0.5, lw_ratio, uw_ratio)

        body_mean = _rolling_mean(body, self.vol_window)
        displacement = np.nan_to_num(body / np.where(body_mean > 0, body_mean, np.nan)) - 1.0

        prev_h = np.concatenate(([h[0]], h[:-1]))
        prev_l = np.concatenate(([l[0]], l[:-1]))
        inter_high = np.minimum(h, prev_h)
        inter_low = np.maximum(l, prev_l)
        overlap = np.clip((inter_high - inter_low) / safe_rng, 0.0, 1.0)
        overlap = np.nan_to_num(overlap, nan=1.0)
        overlap[0] = 1.0

        gap = np.nan_to_num((o - prev_c) / safe_atr)
        gap[0] = 0.0

        vol_mean = _rolling_mean(v.astype(float), self.vol_window)
        rel_vol = np.nan_to_num(v / np.where(vol_mean > 0, vol_mean, np.nan), nan=1.0)

        rng_pct = _rolling_percentile_of_last(rng, self.percentile_window)

        self.mark_success()
        return AnatomySnapshot(
            body=body, range_=rng, true_range=tr, upper_wick=upper_wick,
            lower_wick=lower_wick, body_to_range=body_to_range,
            upper_wick_ratio=uw_ratio, lower_wick_ratio=lw_ratio,
            close_location=close_loc, direction=direction,
            directional_efficiency=eff, expansion_score=expansion,
            compression_score=compression, rejection_score=rejection,
            displacement_score=displacement, overlap=overlap, gap=gap,
            relative_volume=rel_vol, atr=atr, range_percentile=rng_pct,
        )

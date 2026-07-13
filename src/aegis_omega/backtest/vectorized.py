"""Vectorized quick-study backtester.

For research iteration only: evaluates a signal array against forward
returns with per-side costs, without the full order lifecycle. The
event-driven engine remains the source of truth for anything that will
be promoted; this exists to kill weak ideas cheaply first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VectorizedResult:
    n_signals: int
    n_evaluated: int
    hit_rate: float
    mean_net_points: float
    total_net_points: float
    mean_gross_points: float
    cost_points_per_trade: float
    label: str = "IN_SAMPLE"


def evaluate_signals(
    close: np.ndarray,
    signal: np.ndarray,            # +1 long, -1 short, 0 flat at each bar
    point: float,
    horizon: int = 10,
    spread_points: float = 10.0,
    slippage_points: float = 1.5,
    commission_points: float = 0.7,
    label: str = "IN_SAMPLE",
) -> VectorizedResult:
    close = np.asarray(close, dtype=float)
    signal = np.asarray(signal, dtype=float)
    idx = np.flatnonzero(signal != 0)
    idx = idx[idx + horizon < len(close)]
    if len(idx) == 0:
        return VectorizedResult(int((signal != 0).sum()), 0, 0.0, 0.0, 0.0, 0.0,
                                spread_points + slippage_points + commission_points, label)
    fwd_points = (close[idx + horizon] - close[idx]) / point * signal[idx]
    cost = spread_points + slippage_points + commission_points
    net = fwd_points - cost
    return VectorizedResult(
        n_signals=int((signal != 0).sum()),
        n_evaluated=len(idx),
        hit_rate=float((net > 0).mean()),
        mean_net_points=float(net.mean()),
        total_net_points=float(net.sum()),
        mean_gross_points=float(fwd_points.mean()),
        cost_points_per_trade=cost,
        label=label,
    )


def ablation(close: np.ndarray, signal_builders: dict[str, callable], point: float,
             **kwargs) -> dict[str, VectorizedResult]:
    """Run the same study across signal variants (e.g. with a filter removed)
    to measure each component's marginal contribution."""
    return {name: evaluate_signals(close, builder(), point, **kwargs)
            for name, builder in signal_builders.items()}

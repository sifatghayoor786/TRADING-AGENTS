"""Position sizing: stop-based risk sizing with volatility adjustment and
strict lot normalization. Sizes are derived from account equity and the
distance to the protective stop — never from recent wins/losses (no
martingale, no loss-recovery escalation, by construction)."""

from __future__ import annotations

from dataclasses import dataclass

from ..broker.base import SymbolSpec


@dataclass
class SizingResult:
    volume: float
    risk_amount: float
    risk_pct: float
    stop_points: float
    reason: str = ""


def stop_based_size(
    equity: float,
    risk_pct: float,
    entry: float,
    stop: float,
    spec: SymbolSpec,
    volatility_scalar: float = 1.0,
    max_volume_cap: float | None = None,
) -> SizingResult:
    """Volume such that (entry -> stop) loss ≈ equity * risk_pct/100.

    ``volatility_scalar`` in (0, 1] shrinks size in elevated-volatility
    states; it may never exceed 1 (sizes can only be reduced, not
    amplified, by volatility logic).
    """
    if equity <= 0:
        return SizingResult(0.0, 0.0, 0.0, 0.0, "non-positive equity")
    stop_distance = abs(entry - stop)
    if stop_distance <= 0:
        return SizingResult(0.0, 0.0, 0.0, 0.0, "zero stop distance")
    stop_points = stop_distance / spec.point

    scalar = min(max(volatility_scalar, 0.05), 1.0)
    risk_amount = equity * (risk_pct / 100.0) * scalar

    value_per_point_per_lot = spec.tick_value * (spec.point / spec.tick_size)
    if value_per_point_per_lot <= 0:
        return SizingResult(0.0, 0.0, 0.0, stop_points, "invalid tick value")

    raw_volume = risk_amount / (stop_points * value_per_point_per_lot)
    if max_volume_cap is not None:
        raw_volume = min(raw_volume, max_volume_cap)
    volume = spec.normalize_volume(raw_volume)
    if volume <= 0:
        return SizingResult(0.0, 0.0, 0.0, stop_points,
                            f"risk budget too small for minimum lot {spec.volume_min}")

    actual_risk = volume * stop_points * value_per_point_per_lot
    return SizingResult(
        volume=volume,
        risk_amount=round(actual_risk, 2),
        risk_pct=round(actual_risk / equity * 100.0, 4),
        stop_points=round(stop_points, 1),
    )


def volatility_scalar(current_atr: float, baseline_atr: float,
                      max_shrink_ratio: float = 3.0) -> float:
    """Shrink size proportionally when current volatility exceeds baseline.
    Returns 1.0 at/below baseline, down to 1/max_shrink_ratio."""
    if baseline_atr <= 0 or current_atr <= baseline_atr:
        return 1.0
    ratio = min(current_atr / baseline_atr, max_shrink_ratio)
    return 1.0 / ratio

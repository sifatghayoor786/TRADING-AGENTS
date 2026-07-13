"""Range and mean-reversion family: range rotation, statistical mean
reversion, liquidity sweep & reclaim, and structure reversal."""

from __future__ import annotations

import numpy as np

from ..messages.schemas import Direction, Evidence, RegimeLabel, TradeProposal
from .base import MarketView, StrategyAgent

_RANGE_REGIMES = frozenset({RegimeLabel.RANGE, RegimeLabel.COMPRESSED_RANGE})


class RangeRotationAgent(StrategyAgent):
    name = "range_rotation"
    version = "1.1.0"
    purpose = "Fade range extremes with rejection evidence; target the opposite side."
    compatible_regimes = _RANGE_REGIMES
    expected_holding_s = 3 * 3600
    min_rr = 1.5

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        st = view.structure[tf]
        seq = view.sequences[tf]
        if st.range_high is None or st.range_low is None or st.equilibrium is None:
            return None
        atr = view.atr()
        width = st.range_high - st.range_low
        if width < 2.0 * atr:
            return None                          # range too narrow to rotate
        px = view.tick.mid
        edge_zone = 0.15 * width
        if px >= st.range_high - edge_zone and seq.price_rejection:
            direction = Direction.SHORT
            stop = st.range_high + 0.4 * atr
            target = st.equilibrium
        elif px <= st.range_low + edge_zone and seq.price_rejection:
            direction = Direction.LONG
            stop = st.range_low - 0.4 * atr
            target = st.equilibrium
        else:
            return None
        conf = 0.55 + (0.08 if seq.exhaustion else 0.0)
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="range_width_atr", value=round(width / atr, 2), direction="supports"),
            Evidence(key="price_rejection", value=True, direction="supports"),
            Evidence(key="exhaustion", value=seq.exhaustion,
                     direction="supports" if seq.exhaustion else "neutral"),
        ])


class StatisticalMeanReversionAgent(StrategyAgent):
    name = "stat_meanrev"
    version = "1.1.0"
    purpose = "Fade multi-sigma displacement from a rolling mean when trend evidence is absent."
    compatible_regimes = _RANGE_REGIMES | {RegimeLabel.REVERSAL_TRANSITION}
    expected_holding_s = 2 * 3600
    min_rr = 1.3

    def __init__(self, window: int = 50, z_entry: float = 2.2, **kw) -> None:
        super().__init__(**kw)
        self.window = window
        self.z_entry = z_entry

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        c = view.closes(tf)
        if len(c) < self.window + 5:
            return None
        win = c[-self.window:]
        mu = float(np.mean(win))
        sigma = float(np.std(win))
        if sigma <= 0:
            return None
        z = (float(c[-1]) - mu) / sigma
        if abs(z) < self.z_entry:
            return None
        st = view.structure[tf]
        if st.trend_direction != 0 and np.sign(z) == st.trend_direction:
            return None                          # never fade an active trend leg
        a = view.anatomy[tf]
        if float(a.displacement_score[-1]) > 1.5:
            return None                          # don't stand in front of displacement
        atr = view.atr()
        direction = Direction.SHORT if z > 0 else Direction.LONG
        ref = view.tick.bid if direction == Direction.SHORT else view.tick.ask
        stop = ref + 1.5 * atr if direction == Direction.SHORT else ref - 1.5 * atr
        target = mu
        conf = 0.5 + 0.08 * min(abs(z) - self.z_entry, 2.0)
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="zscore", value=round(z, 2), direction="supports"),
            Evidence(key="rolling_mean", value=round(mu, 6)),
            Evidence(key="no_trend_conflict", value=True, direction="supports"),
        ])


class LiquiditySweepReclaimAgent(StrategyAgent):
    name = "sweep_reclaim"
    version = "1.1.0"
    purpose = "Enter after a stop-run through a liquidity pool is reclaimed (sweep and reclaim)."
    compatible_regimes = frozenset(set(RegimeLabel) - {RegimeLabel.ILLIQUID, RegimeLabel.SPREAD_DISTORTED,
                                                       RegimeLabel.ABNORMAL, RegimeLabel.UNKNOWN})
    expected_holding_s = 2 * 3600
    min_rr = 1.8

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        seq = view.sequences[tf]
        if not seq.sweep_and_reclaim or seq.sweep_direction == 0:
            return None
        arrays = view.arrays[tf]
        atr = view.atr()
        direction = Direction.LONG if seq.sweep_direction > 0 else Direction.SHORT
        sweep_extreme = float(arrays["low"][-1]) if direction == Direction.LONG else float(arrays["high"][-1])
        stop = sweep_extreme - 0.2 * atr if direction == Direction.LONG else sweep_extreme + 0.2 * atr
        ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
        risk = abs(ref - stop)
        if risk <= 0 or risk > 2.5 * atr:
            return None
        target = ref + 2.0 * risk if direction == Direction.LONG else ref - 2.0 * risk
        a = view.anatomy[tf]
        wick = float(a.lower_wick_ratio[-1] if direction == Direction.LONG else a.upper_wick_ratio[-1])
        conf = 0.55 + 0.15 * wick
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="sweep_and_reclaim", value=True, direction="supports"),
            Evidence(key="wick_ratio", value=round(wick, 2), direction="supports"),
            Evidence(key="relative_volume", value=round(float(a.relative_volume[-1]), 2)),
        ])


class StructureReversalAgent(StrategyAgent):
    name = "structure_reversal"
    version = "1.1.0"
    purpose = "Trade confirmed change-of-character reversals in mature trends."
    compatible_regimes = frozenset({RegimeLabel.REVERSAL_TRANSITION, RegimeLabel.WEAK_TREND,
                                    RegimeLabel.VOLATILITY_EXPANSION})
    expected_holding_s = 6 * 3600
    min_rr = 2.0

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        st = view.structure[tf]
        seq = view.sequences[tf]
        if not st.choch or st.last_bos_direction == 0:
            return None
        if st.trend_maturity < 0.5:
            return None                          # only reverse mature trends
        if not (seq.exhaustion or seq.sweep_and_reclaim or seq.momentum_decay):
            return None
        atr = view.atr()
        direction = Direction.LONG if st.last_bos_direction > 0 else Direction.SHORT
        ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
        extreme = st.swing_low if direction == Direction.LONG else st.swing_high
        if extreme is None:
            return None
        stop = extreme - 0.3 * atr if direction == Direction.LONG else extreme + 0.3 * atr
        risk = abs(ref - stop)
        if risk <= 0 or risk > 3 * atr:
            return None
        target = ref + 2.2 * risk if direction == Direction.LONG else ref - 2.2 * risk
        conf = 0.52 + 0.1 * st.trend_maturity + (0.06 if seq.exhaustion else 0.0)
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="choch", value=True, direction="supports"),
            Evidence(key="prior_trend_maturity", value=round(st.trend_maturity, 2), direction="supports"),
            Evidence(key="exhaustion", value=seq.exhaustion),
        ])

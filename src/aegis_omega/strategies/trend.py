"""Trend-following specialists: continuation, deep pullback, shallow
pullback scalping, multi-timeframe continuation and momentum expansion."""

from __future__ import annotations

import numpy as np

from ..messages.schemas import Direction, Evidence, RegimeLabel, TradeProposal
from .base import MarketView, StrategyAgent

_TREND_REGIMES = frozenset(
    {RegimeLabel.STRONG_TREND, RegimeLabel.WEAK_TREND, RegimeLabel.ORDERLY_PULLBACK_TREND}
)


class TrendContinuationAgent(StrategyAgent):
    name = "trend_continuation"
    version = "1.1.0"
    purpose = "Join an established trend after a fresh break of structure with displacement."
    compatible_regimes = _TREND_REGIMES
    required_timeframes = ("M15",)
    expected_holding_s = 4 * 3600
    min_rr = 1.5

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        st = view.structure[tf]
        seq = view.sequences[tf]
        a = view.anatomy[tf]
        if st.trend_direction == 0 or st.last_bos_direction != st.trend_direction:
            return None
        if st.trend_maturity > 0.8:
            return None                       # late-trend entries excluded
        if not seq.impulse or seq.impulse_direction != st.trend_direction:
            return None
        atr = view.atr()
        direction = Direction.LONG if st.trend_direction > 0 else Direction.SHORT
        ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
        swing = st.swing_low if direction == Direction.LONG else st.swing_high
        if swing is None:
            return None
        stop = swing - 0.3 * atr if direction == Direction.LONG else swing + 0.3 * atr
        risk = abs(ref - stop)
        if risk > 3.0 * atr:
            return None                       # structurally too far from protection
        target = ref + 2.0 * risk if direction == Direction.LONG else ref - 2.0 * risk
        conf = 0.55 + 0.15 * float(a.directional_efficiency[-1]) + 0.1 * (1.0 - st.trend_maturity)
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="bos_direction", value=float(st.last_bos_direction), direction="supports"),
            Evidence(key="impulse", value=True, direction="supports"),
            Evidence(key="trend_maturity", value=round(st.trend_maturity, 2),
                     direction="opposes" if st.trend_maturity > 0.5 else "supports"),
            Evidence(key="directional_efficiency", value=round(float(a.directional_efficiency[-1]), 3),
                     direction="supports"),
        ])


class DeepPullbackAgent(StrategyAgent):
    name = "deep_pullback"
    version = "1.1.0"
    purpose = "Enter trend resumptions from deep (50-80%) retracements into discount/premium."
    compatible_regimes = frozenset({RegimeLabel.ORDERLY_PULLBACK_TREND, RegimeLabel.WEAK_TREND})
    required_timeframes = ("M15",)
    expected_holding_s = 6 * 3600
    min_rr = 2.0

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        st = view.structure[tf]
        seq = view.sequences[tf]
        if st.trend_direction == 0 or st.swing_high is None or st.swing_low is None:
            return None
        leg = st.swing_high - st.swing_low
        if leg <= 0:
            return None
        px = view.tick.mid
        retrace = (st.swing_high - px) / leg if st.trend_direction > 0 else (px - st.swing_low) / leg
        if not (0.5 <= retrace <= 0.8):
            return None
        if not (seq.correction or seq.micro_pullback or seq.price_rejection):
            return None
        atr = view.atr()
        direction = Direction.LONG if st.trend_direction > 0 else Direction.SHORT
        if direction == Direction.LONG and view.structure[tf].in_discount is False:
            return None
        if direction == Direction.SHORT and view.structure[tf].premium is False:
            return None
        stop = (st.swing_low - 0.25 * atr) if direction == Direction.LONG else (st.swing_high + 0.25 * atr)
        target = st.swing_high if direction == Direction.LONG else st.swing_low
        conf = 0.52 + 0.2 * (retrace - 0.5) / 0.3 + (0.08 if seq.price_rejection else 0.0)
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="retracement", value=round(retrace, 3), direction="supports"),
            Evidence(key="rejection", value=seq.price_rejection, direction="supports"),
            Evidence(key="location", value="discount" if direction == Direction.LONG else "premium",
                     direction="supports"),
        ])


class ShallowPullbackScalper(StrategyAgent):
    name = "shallow_pullback_scalper"
    version = "1.1.0"
    purpose = "Scalp micro-pullbacks (1-2 bars) inside strong impulsive trends."
    compatible_regimes = frozenset({RegimeLabel.STRONG_TREND})
    required_timeframes = ()
    expected_holding_s = 20 * 60
    signal_ttl_s = 90.0
    max_spread_points = 15.0
    cost_sensitivity = 0.9
    min_rr = 1.2

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        seq = view.sequences[tf]
        st = view.structure[tf]
        a = view.anatomy[tf]
        if not seq.micro_pullback or st.trend_direction == 0:
            return None
        if float(a.directional_efficiency[-1]) < 0.55:
            return None
        atr = view.atr()
        direction = Direction.LONG if st.trend_direction > 0 else Direction.SHORT
        ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
        stop = ref - 1.0 * atr if direction == Direction.LONG else ref + 1.0 * atr
        target = ref + 1.3 * atr if direction == Direction.LONG else ref - 1.3 * atr
        conf = 0.54 + 0.2 * float(a.directional_efficiency[-1])
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="micro_pullback", value=True, direction="supports"),
            Evidence(key="efficiency", value=round(float(a.directional_efficiency[-1]), 3),
                     direction="supports"),
        ])


class MTFContinuationAgent(StrategyAgent):
    name = "mtf_continuation"
    version = "1.1.0"
    purpose = "Continuation entries only when context TF trend, execution TF structure and entry timing align."
    compatible_regimes = _TREND_REGIMES | {RegimeLabel.BREAKOUT_TRANSITION}
    required_timeframes = ("H1",)
    expected_holding_s = 8 * 3600
    min_rr = 1.8

    def propose(self, view: MarketView) -> TradeProposal | None:
        ctx = view.structure.get(view.context_tf)
        ex = view.structure[view.execution_tf]
        seq = view.sequences[view.execution_tf]
        if ctx is None or ctx.trend_direction == 0:
            return None
        if ex.trend_direction != ctx.trend_direction:
            return None                        # structural conflict — abstain
        if not (seq.impulse or seq.breakout_acceptance or seq.micro_pullback):
            return None
        if seq.impulse and seq.impulse_direction != ctx.trend_direction:
            return None
        atr = view.atr()
        direction = Direction.LONG if ctx.trend_direction > 0 else Direction.SHORT
        ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
        swing = ex.swing_low if direction == Direction.LONG else ex.swing_high
        stop = (swing - 0.3 * atr) if (direction == Direction.LONG and swing) else \
               (swing + 0.3 * atr) if swing else \
               (ref - 1.8 * atr if direction == Direction.LONG else ref + 1.8 * atr)
        risk = abs(ref - stop)
        if risk <= 0 or risk > 3 * atr:
            return None
        target = ref + 2.2 * risk if direction == Direction.LONG else ref - 2.2 * risk
        conf = 0.58 + 0.1 * (1 - ctx.trend_maturity)
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="context_trend", value=float(ctx.trend_direction), direction="supports"),
            Evidence(key="alignment", value=True, direction="supports"),
            Evidence(key="context_maturity", value=round(ctx.trend_maturity, 2),
                     direction="opposes" if ctx.trend_maturity > 0.6 else "neutral"),
        ])


class MomentumExpansionAgent(StrategyAgent):
    name = "momentum_expansion"
    version = "1.1.0"
    purpose = "Ride fresh volatility expansions with displacement in one direction."
    compatible_regimes = frozenset({RegimeLabel.VOLATILITY_EXPANSION, RegimeLabel.BREAKOUT_TRANSITION,
                                    RegimeLabel.STRONG_TREND})
    expected_holding_s = 45 * 60
    signal_ttl_s = 120.0
    min_rr = 1.4

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        a = view.anatomy[tf]
        seq = view.sequences[tf]
        if float(a.expansion_score[-1]) < 0.8 or float(a.displacement_score[-1]) < 0.8:
            return None
        d = int(a.direction[-1])
        if d == 0 or seq.exhaustion or seq.momentum_decay:
            return None
        if float(a.close_location[-1]) < 0.7 and d > 0:
            return None                        # expansion bar must close strong
        if float(a.close_location[-1]) > 0.3 and d < 0:
            return None
        atr = view.atr()
        direction = Direction.LONG if d > 0 else Direction.SHORT
        ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
        arrays = view.arrays[tf]
        bar_mid = (float(arrays["high"][-1]) + float(arrays["low"][-1])) / 2
        stop = min(bar_mid, ref - 0.8 * atr) if direction == Direction.LONG else max(bar_mid, ref + 0.8 * atr)
        risk = abs(ref - stop)
        if risk <= 0:
            return None
        target = ref + 1.6 * risk if direction == Direction.LONG else ref - 1.6 * risk
        conf = 0.53 + 0.12 * min(float(a.displacement_score[-1]), 2.0) / 2.0 \
               + 0.08 * min(float(a.relative_volume[-1]), 3.0) / 3.0
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="expansion_score", value=round(float(a.expansion_score[-1]), 2), direction="supports"),
            Evidence(key="displacement_score", value=round(float(a.displacement_score[-1]), 2), direction="supports"),
            Evidence(key="relative_volume", value=round(float(a.relative_volume[-1]), 2), direction="supports"),
        ])

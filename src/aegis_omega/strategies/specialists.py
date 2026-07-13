"""Instrument and cost specialists: gold, FX majors scalping, JPY crosses,
cost-aware micro-scalping and the adaptive exit specialist."""

from __future__ import annotations

import numpy as np

from ..messages.schemas import Direction, Evidence, RegimeLabel, SessionName, TradeProposal
from .base import MarketView, StrategyAgent

_LIQUID_SESSIONS = frozenset({SessionName.LONDON, SessionName.NEWYORK, SessionName.LONDON_NY_OVERLAP})


class IntradayGoldSpecialist(StrategyAgent):
    name = "gold_specialist"
    version = "1.1.0"
    purpose = "XAUUSD intraday: session-level sweeps and displacement continuations, gold-calibrated."
    compatible_symbols = frozenset({"XAUUSD", "XAGUSD"})
    compatible_sessions = _LIQUID_SESSIONS
    compatible_regimes = frozenset(set(RegimeLabel) - {RegimeLabel.ILLIQUID, RegimeLabel.SPREAD_DISTORTED,
                                                       RegimeLabel.ABNORMAL, RegimeLabel.UNKNOWN,
                                                       RegimeLabel.POST_NEWS_INSTABILITY})
    max_spread_points = 45.0
    expected_holding_s = 90 * 60
    min_rr = 1.5

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        seq = view.sequences[tf]
        a = view.anatomy[tf]
        st = view.structure[tf]
        atr = view.atr()
        # Path A: sweep of session extreme and reclaim.
        if seq.sweep_and_reclaim and seq.sweep_direction != 0:
            direction = Direction.LONG if seq.sweep_direction > 0 else Direction.SHORT
            arrays = view.arrays[tf]
            extreme = float(arrays["low"][-1]) if direction == Direction.LONG else float(arrays["high"][-1])
            stop = extreme - 0.25 * atr if direction == Direction.LONG else extreme + 0.25 * atr
            ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
            risk = abs(ref - stop)
            if 0 < risk <= 2.5 * atr:
                target = ref + 2.0 * risk if direction == Direction.LONG else ref - 2.0 * risk
                return self._mk(view, direction, stop, target, 0.58, 0.42, [
                    Evidence(key="gold_sweep_reclaim", value=True, direction="supports"),
                ])
        # Path B: displacement continuation with trend alignment.
        if st.trend_direction != 0 and float(a.displacement_score[-1]) > 1.0 \
                and int(a.direction[-1]) == st.trend_direction and not seq.exhaustion:
            direction = Direction.LONG if st.trend_direction > 0 else Direction.SHORT
            ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
            stop = ref - 1.2 * atr if direction == Direction.LONG else ref + 1.2 * atr
            target = ref + 1.9 * atr if direction == Direction.LONG else ref - 1.9 * atr
            return self._mk(view, direction, stop, target, 0.55, 0.45, [
                Evidence(key="gold_displacement", value=round(float(a.displacement_score[-1]), 2),
                         direction="supports"),
                Evidence(key="trend_alignment", value=True, direction="supports"),
            ])
        return None


class MajorFXScalpingAgent(StrategyAgent):
    name = "fx_major_scalper"
    version = "1.1.0"
    purpose = "Scalp EURUSD/GBPUSD/USDJPY momentum bursts in high-liquidity sessions only."
    compatible_symbols = frozenset({"EURUSD", "GBPUSD", "USDJPY"})
    compatible_sessions = _LIQUID_SESSIONS
    compatible_regimes = frozenset({RegimeLabel.STRONG_TREND, RegimeLabel.VOLATILITY_EXPANSION,
                                    RegimeLabel.BREAKOUT_TRANSITION})
    max_spread_points = 12.0
    cost_sensitivity = 0.9
    expected_holding_s = 15 * 60
    signal_ttl_s = 60.0
    min_rr = 1.1

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        a = view.anatomy[tf]
        seq = view.sequences[tf]
        if abs(seq.trend_bar_sequence) < 2 or seq.momentum_decay:
            return None
        if float(a.directional_efficiency[-1]) < 0.65:
            return None
        atr = view.atr()
        spread = view.tick.ask - view.tick.bid
        if spread > 0.25 * atr:
            return None                          # cost dominates at this scale
        d = 1 if seq.trend_bar_sequence > 0 else -1
        direction = Direction.LONG if d > 0 else Direction.SHORT
        ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
        stop = ref - 0.9 * atr if direction == Direction.LONG else ref + 0.9 * atr
        target = ref + 1.1 * atr if direction == Direction.LONG else ref - 1.1 * atr
        conf = 0.54 + 0.05 * min(abs(seq.trend_bar_sequence), 4)
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="trend_bar_run", value=float(seq.trend_bar_sequence), direction="supports"),
            Evidence(key="spread_to_atr", value=round(spread / atr, 3), direction="supports"),
        ])


class JPYCrossSpecialist(StrategyAgent):
    name = "jpy_cross_specialist"
    version = "1.1.0"
    purpose = "JPY crosses: Tokyo-session structure plus London-open continuation/reversal behaviour."
    compatible_symbols = frozenset({"USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "NZDJPY", "CADJPY", "CHFJPY"})
    compatible_sessions = frozenset({SessionName.TOKYO, SessionName.LONDON,
                                     SessionName.TOKYO_LONDON_OVERLAP})
    compatible_regimes = frozenset(set(RegimeLabel) - {RegimeLabel.ILLIQUID, RegimeLabel.SPREAD_DISTORTED,
                                                       RegimeLabel.ABNORMAL, RegimeLabel.UNKNOWN})
    max_spread_points = 25.0
    expected_holding_s = 3 * 3600
    min_rr = 1.5

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        st = view.structure[tf]
        seq = view.sequences[tf]
        # Tokyo range boundaries become the London-open playbook: a sweep of the
        # Tokyo high/low followed by reclaim trades back into the range.
        tokyo_high = view.extras.get("session_high")
        tokyo_low = view.extras.get("session_low")
        if tokyo_high is None or tokyo_low is None:
            return None
        atr = view.atr()
        px = view.tick.mid
        if seq.sweep_and_reclaim and seq.sweep_direction > 0 and abs(px - tokyo_low) < 1.5 * atr:
            stop = float(view.arrays[tf]["low"][-1]) - 0.25 * atr
            target = tokyo_high
            return self._mk(view, Direction.LONG, stop, target, 0.57, 0.43, [
                Evidence(key="tokyo_low_sweep", value=True, direction="supports"),
            ])
        if seq.sweep_and_reclaim and seq.sweep_direction < 0 and abs(px - tokyo_high) < 1.5 * atr:
            stop = float(view.arrays[tf]["high"][-1]) + 0.25 * atr
            target = tokyo_low
            return self._mk(view, Direction.SHORT, stop, target, 0.57, 0.43, [
                Evidence(key="tokyo_high_sweep", value=True, direction="supports"),
            ])
        # Continuation: acceptance beyond the Tokyo range with structure agreement.
        if seq.breakout_acceptance and st.trend_direction != 0:
            direction = Direction.LONG if st.trend_direction > 0 else Direction.SHORT
            ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
            boundary = tokyo_high if direction == Direction.LONG else tokyo_low
            stop = boundary - 0.5 * atr if direction == Direction.LONG else boundary + 0.5 * atr
            risk = abs(ref - stop)
            if 0 < risk <= 2.5 * atr:
                target = ref + 1.8 * risk if direction == Direction.LONG else ref - 1.8 * risk
                return self._mk(view, direction, stop, target, 0.55, 0.45, [
                    Evidence(key="tokyo_range_acceptance", value=True, direction="supports"),
                ])
        return None


class CostAwareMicroScalper(StrategyAgent):
    name = "micro_scalper"
    version = "1.1.0"
    purpose = "Sub-15-minute scalps taken ONLY when expected edge clears total cost by a margin."
    compatible_sessions = _LIQUID_SESSIONS
    compatible_regimes = frozenset({RegimeLabel.STRONG_TREND, RegimeLabel.VOLATILITY_EXPANSION})
    max_spread_points = 10.0
    cost_sensitivity = 1.0
    expected_holding_s = 8 * 60
    signal_ttl_s = 45.0
    min_rr = 1.0

    #: expected edge must exceed cost by this multiple (break-even analysis)
    edge_cost_multiple: float = 2.0

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        a = view.anatomy[tf]
        seq = view.sequences[tf]
        if not seq.impulse or seq.momentum_decay or seq.exhaustion:
            return None
        atr = view.atr()
        spread = view.tick.ask - view.tick.bid
        est_slippage = view.liquidity.slippage_risk_points * view.point
        total_cost = spread + est_slippage
        expected_move = 0.8 * atr                # conservative continuation estimate
        if expected_move < self.edge_cost_multiple * total_cost:
            return None                          # edge below cost — abstain (hard rule)
        d = seq.impulse_direction
        direction = Direction.LONG if d > 0 else Direction.SHORT
        ref = view.tick.ask if direction == Direction.LONG else view.tick.bid
        stop = ref - 0.7 * atr if direction == Direction.LONG else ref + 0.7 * atr
        target = ref + expected_move if direction == Direction.LONG else ref - expected_move
        conf = 0.53 + 0.1 * float(a.directional_efficiency[-1])
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="edge_to_cost", value=round(expected_move / max(total_cost, 1e-12), 2),
                     direction="supports"),
            Evidence(key="impulse", value=True, direction="supports"),
        ])


class AdaptiveExitSpecialist(StrategyAgent):
    """Not an entry strategy: advises exit adjustments for open positions.

    Registered in the swarm so its health/latency are supervised like any
    agent; the position-management layer calls :meth:`advise` directly.
    """

    name = "adaptive_exit"
    version = "1.1.0"
    purpose = "Advise stop/target adjustments from momentum decay, regime change and volatility state."
    compatible_regimes = frozenset(set(RegimeLabel))

    def propose(self, view: MarketView) -> TradeProposal | None:
        return None                              # never proposes entries

    def advise(self, view: MarketView, direction: str, entry_price: float,
               current_stop: float | None) -> dict:
        tf = view.execution_tf
        a = view.anatomy[tf]
        seq = view.sequences[tf]
        regime = view.regime.get(tf)
        atr = view.atr()
        advice: dict = {"tighten": False, "exit_now": False, "new_stop": None, "reasons": []}
        px = view.tick.mid
        in_profit = (px > entry_price) if direction == "LONG" else (px < entry_price)

        if seq.exhaustion and in_profit:
            advice["exit_now"] = True
            advice["reasons"].append("exhaustion_in_profit")
        elif seq.momentum_decay and in_profit:
            advice["tighten"] = True
            advice["reasons"].append("momentum_decay")
        if regime is not None and regime.label in (RegimeLabel.REVERSAL_TRANSITION,
                                                   RegimeLabel.POST_NEWS_INSTABILITY):
            advice["tighten"] = True
            advice["reasons"].append(f"regime:{regime.label.value}")
        if advice["tighten"]:
            candidate = px - 0.8 * atr if direction == "LONG" else px + 0.8 * atr
            if current_stop is None or (direction == "LONG" and candidate > current_stop) \
                    or (direction == "SHORT" and candidate < current_stop):
                advice["new_stop"] = candidate   # only ever tightens, never widens
        return advice

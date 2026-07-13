"""Breakout family: acceptance, failed breakout (fade), volatility
compression breakout and session-opening range strategies."""

from __future__ import annotations

import numpy as np

from ..messages.schemas import Action, Direction, Evidence, RegimeLabel, SessionName, TradeProposal
from .base import MarketView, StrategyAgent


class BreakoutAcceptanceAgent(StrategyAgent):
    name = "breakout_acceptance"
    version = "1.1.0"
    purpose = "Enter after price breaks a defined range AND holds beyond it (acceptance, not touch)."
    compatible_regimes = frozenset({RegimeLabel.BREAKOUT_TRANSITION, RegimeLabel.VOLATILITY_EXPANSION,
                                    RegimeLabel.STRONG_TREND, RegimeLabel.COMPRESSED_RANGE})
    expected_holding_s = 3 * 3600
    min_rr = 1.5

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        seq = view.sequences[tf]
        st = view.structure[tf]
        if not seq.breakout_acceptance or st.range_high is None or st.range_low is None:
            return None
        px = view.tick.mid
        atr = view.atr()
        if px > st.range_high:
            direction = Direction.LONG
            stop = st.range_high - 0.5 * atr      # back inside = invalidated
            target = px + 2.0 * (px - stop)
        elif px < st.range_low:
            direction = Direction.SHORT
            stop = st.range_low + 0.5 * atr
            target = px - 2.0 * (stop - px)
        else:
            return None
        a = view.anatomy[tf]
        conf = 0.55 + 0.1 * min(float(a.relative_volume[-1]), 2.0) / 2.0
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="breakout_acceptance", value=True, direction="supports"),
            Evidence(key="range_high", value=st.range_high), Evidence(key="range_low", value=st.range_low),
        ])


class FailedBreakoutAgent(StrategyAgent):
    name = "failed_breakout"
    version = "1.1.0"
    purpose = "Fade breakouts that broke a boundary and closed back inside the range."
    compatible_regimes = frozenset({RegimeLabel.RANGE, RegimeLabel.COMPRESSED_RANGE,
                                    RegimeLabel.REVERSAL_TRANSITION})
    expected_holding_s = 2 * 3600
    min_rr = 1.5

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        seq = view.sequences[tf]
        st = view.structure[tf]
        if not seq.breakout_rejection or st.range_high is None or st.range_low is None or st.equilibrium is None:
            return None
        arrays = view.arrays[tf]
        atr = view.atr()
        last_h, last_l = float(arrays["high"][-2]), float(arrays["low"][-2])
        px = view.tick.mid
        if last_h > st.range_high and px < st.range_high:
            direction = Direction.SHORT
            stop = last_h + 0.3 * atr
            target = st.equilibrium
        elif last_l < st.range_low and px > st.range_low:
            direction = Direction.LONG
            stop = last_l - 0.3 * atr
            target = st.equilibrium
        else:
            return None
        conf = 0.56
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="breakout_rejection", value=True, direction="supports"),
            Evidence(key="target", value="equilibrium"),
        ])


class VolatilityCompressionAgent(StrategyAgent):
    name = "volatility_compression"
    version = "1.1.0"
    purpose = "Place stop orders around multi-bar compression coils; enter on the expansion side."
    compatible_regimes = frozenset({RegimeLabel.COMPRESSED_RANGE})
    expected_holding_s = 90 * 60
    signal_ttl_s = 900.0
    min_rr = 1.6

    def propose(self, view: MarketView) -> TradeProposal | None:
        tf = view.execution_tf
        a = view.anatomy[tf]
        if float(np.mean(a.compression_score[-6:])) < 0.4:
            return None
        arrays = view.arrays[tf]
        coil_high = float(np.max(arrays["high"][-6:]))
        coil_low = float(np.min(arrays["low"][-6:]))
        atr = view.atr()
        if (coil_high - coil_low) > 1.5 * atr:
            return None
        buffer = max(2 * view.point, 0.1 * atr)
        entry = coil_high + buffer
        stop = coil_low - buffer
        target = entry + 2.0 * (entry - stop)
        conf = 0.52 + 0.15 * float(np.mean(a.compression_score[-6:]))
        # Long side stop order; the debate layer treats the coil symmetrically —
        # opposite side is proposed by the same agent on the next evaluation if hit.
        return self._mk(view, Direction.LONG, stop, target, conf, 1 - conf, [
            Evidence(key="compression_mean6", value=round(float(np.mean(a.compression_score[-6:])), 3),
                     direction="supports"),
            Evidence(key="coil_width_atr", value=round((coil_high - coil_low) / atr, 2), direction="supports"),
        ], order_action=Action.PLACE_BUY_STOP, entry=entry)


class SessionOpeningAgent(StrategyAgent):
    name = "session_opening"
    version = "1.1.0"
    purpose = "Trade the first directional commitment out of the London/NY opening range."
    compatible_sessions = frozenset({SessionName.LONDON, SessionName.NEWYORK,
                                     SessionName.LONDON_NY_OVERLAP})
    compatible_regimes = frozenset(set(RegimeLabel) - {RegimeLabel.ILLIQUID, RegimeLabel.SPREAD_DISTORTED,
                                                       RegimeLabel.ABNORMAL, RegimeLabel.POST_NEWS_INSTABILITY})
    expected_holding_s = 2 * 3600
    signal_ttl_s = 240.0
    min_rr = 1.5

    def propose(self, view: MarketView) -> TradeProposal | None:
        st = view.structure[view.execution_tf]
        or_high = view.extras.get("opening_range_high")
        or_low = view.extras.get("opening_range_low")
        session_age_s = view.extras.get("session_age_s", 1e9)
        if or_high is None or or_low is None:
            return None
        if not (15 * 60 <= session_age_s <= 120 * 60):
            return None                        # only in the first two hours, after OR forms
        px = view.tick.mid
        atr = view.atr()
        or_mid = (or_high + or_low) / 2
        a = view.anatomy[view.execution_tf]
        if px > or_high and float(a.direction[-1]) > 0 and float(a.body_to_range[-1]) > 0.5:
            direction, stop = Direction.LONG, or_mid
        elif px < or_low and float(a.direction[-1]) < 0 and float(a.body_to_range[-1]) > 0.5:
            direction, stop = Direction.SHORT, or_mid
        else:
            return None
        risk = abs(px - stop)
        if risk < 0.3 * atr:
            return None
        target = px + 1.8 * risk if direction == Direction.LONG else px - 1.8 * risk
        conf = 0.55
        return self._mk(view, direction, stop, target, conf, 1 - conf, [
            Evidence(key="opening_range", value=f"{or_low}-{or_high}", direction="supports"),
            Evidence(key="session_age_min", value=round(session_age_s / 60, 1)),
        ])

"""Auction and Market Structure Agent — combines swings, ranges and levels
into a single typed StructureReport."""

from __future__ import annotations

import time

import numpy as np

from ..core.agent import AgentBase
from ..messages.schemas import AgentEnvelope, Evidence, StructureReport
from .levels import build_levels
from .swings import analyze_structure


class MarketStructureAgent(AgentBase):
    kind = "structure"
    name = "auction"
    version = "1.2.0"
    purpose = "Objective market structure: swings, BOS/CHOCH, ranges, premium/discount, liquidity, FVGs."

    def __init__(self, swing_k: int = 3, **kw) -> None:
        super().__init__(**kw)
        self.swing_k = swing_k

    def report(
        self,
        symbol: str,
        timeframe: str,
        time_s: np.ndarray,
        o: np.ndarray,
        h: np.ndarray,
        l: np.ndarray,
        c: np.ndarray,
        atr: float,
        point: float,
        session_start_ts: int | None = None,
    ) -> StructureReport:
        t0 = time.monotonic()
        state = analyze_structure(h, l, c, k=self.swing_k)
        levels = build_levels(time_s, o, h, l, c, atr, point, session_start_ts)

        px = float(c[-1])
        dist_liq = None
        nearest = []
        if levels.liquidity_above:
            nearest.append(abs(levels.liquidity_above[0] - px))
        if levels.liquidity_below:
            nearest.append(abs(levels.liquidity_below[0] - px))
        if nearest and atr > 0:
            dist_liq = min(nearest) / atr

        evidence = [
            Evidence(key="trend_direction", value=float(state.trend_direction)),
            Evidence(key="trend_maturity", value=round(state.trend_maturity, 3)),
            Evidence(key="bos_direction", value=float(state.last_bos_direction)),
            Evidence(key="choch", value=state.choch),
        ]
        if levels.range_ is not None:
            evidence.append(Evidence(key="range_width_atr", value=round(levels.range_.width_atr, 2)))

        latency = self.observe_latency(t0)
        self.mark_success()
        return StructureReport(
            envelope=AgentEnvelope(
                agent_id=self.agent_id, agent_version=self.version,
                ts_utc=self.clock.ts(), latency_ms=latency,
            ),
            symbol=symbol, timeframe=timeframe,
            trend_direction=state.trend_direction,
            trend_maturity=state.trend_maturity,
            last_bos_direction=state.last_bos_direction,
            choch=state.choch,
            swing_high=state.swing_high, swing_low=state.swing_low,
            range_high=levels.range_.high if levels.range_ else None,
            range_low=levels.range_.low if levels.range_ else None,
            equilibrium=levels.range_.equilibrium if levels.range_ else None,
            premium=levels.range_.in_premium if levels.range_ else None,
            in_discount=(not levels.range_.in_premium) if levels.range_ else None,
            distance_to_liquidity_atr=dist_liq,
            fvg_above=levels.fvg_above, fvg_below=levels.fvg_below,
            equal_highs=levels.equal_highs, equal_lows=levels.equal_lows,
            evidence=evidence,
        )

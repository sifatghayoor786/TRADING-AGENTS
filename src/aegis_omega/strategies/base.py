"""Strategy agent contract.

Every strategy declares its compatibility envelope (symbols, sessions,
regimes, timeframes, spread/cost limits) and either produces a fully
specified typed :class:`TradeProposal` or a typed :class:`Abstention`
with machine-readable reasons. Silence is not allowed; abstention is a
first-class, auditable output.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.agent import AgentBase
from ..core.ids import new_uuid
from ..features.anatomy import AnatomySnapshot
from ..features.sequences import SequenceFlags
from ..messages.schemas import (
    Action,
    AgentEnvelope,
    Direction,
    Evidence,
    LiquidityReport,
    RegimeLabel,
    RegimeReport,
    SessionName,
    SessionReport,
    StructureReport,
    TickMsg,
    TradeProposal,
)


@dataclass
class MarketView:
    """Immutable snapshot handed to every strategy on evaluation."""

    symbol: str
    execution_tf: str
    entry_tf: str
    context_tf: str
    ts: float
    point: float
    digits: int
    tick: TickMsg
    arrays: dict[str, dict[str, np.ndarray]]          # tf -> {time, open, high, low, close, ...}
    anatomy: dict[str, AnatomySnapshot]
    sequences: dict[str, SequenceFlags]
    structure: dict[str, StructureReport]
    regime: dict[str, RegimeReport]
    session: SessionReport
    liquidity: LiquidityReport
    extras: dict[str, Any] = field(default_factory=dict)

    def atr(self, tf: str | None = None) -> float:
        a = self.anatomy[tf or self.execution_tf]
        return float(a.atr[-1])

    def closes(self, tf: str | None = None) -> np.ndarray:
        return self.arrays[tf or self.execution_tf]["close"]

    def bar_time(self, tf: str | None = None) -> int:
        return int(self.arrays[tf or self.execution_tf]["time"][-1])


@dataclass
class Abstention:
    strategy_id: str
    symbol: str
    reasons: list[str]
    ts: float = 0.0


class StrategyAgent(AgentBase):
    """Base class for all swarm strategies."""

    kind = "strategy"
    name = "base"
    version = "1.0.0"
    purpose = ""

    # ---- compatibility declarations (overridden per strategy) -------------
    compatible_symbols: frozenset[str] | None = None          # None = all
    compatible_sessions: frozenset[SessionName] | None = None
    compatible_regimes: frozenset[RegimeLabel] = frozenset()
    required_timeframes: tuple[str, ...] = ()
    max_spread_points: float = 30.0
    cost_sensitivity: float = 0.5          # 0 insensitive .. 1 must have huge edge vs cost
    expected_holding_s: float = 3600.0
    signal_ttl_s: float = 300.0
    min_rr: float = 1.2                    # minimum reward-to-risk to propose
    default_confidence: float = 0.55

    @property
    def strategy_id(self) -> str:
        return self.agent_id

    # ---- public entry point -------------------------------------------------

    def evaluate(self, view: MarketView) -> TradeProposal | Abstention:
        t0 = time.monotonic()
        reasons = self._gate(view)
        if reasons:
            self.observe_latency(t0)
            self.mark_success()
            return Abstention(self.strategy_id, view.symbol, reasons, ts=view.ts)
        try:
            result = self.propose(view)
        except Exception:
            self.mark_error()
            raise
        self.observe_latency(t0)
        self.mark_success()
        if result is None:
            return Abstention(self.strategy_id, view.symbol, ["no_setup"], ts=view.ts)
        return result

    def _gate(self, view: MarketView) -> list[str]:
        """Universal abstention conditions checked before strategy logic."""
        reasons: list[str] = []
        if self.compatible_symbols is not None and view.symbol not in self.compatible_symbols:
            reasons.append("incompatible_symbol")
        if self.compatible_sessions is not None and view.session.session not in self.compatible_sessions:
            reasons.append(f"incompatible_session:{view.session.session.value}")
        regime = view.regime.get(view.execution_tf)
        if regime is not None and self.compatible_regimes and regime.label not in self.compatible_regimes:
            reasons.append(f"incompatible_regime:{regime.label.value}")
        spread_pts = (view.tick.ask - view.tick.bid) / view.point
        if spread_pts > self.max_spread_points:
            reasons.append(f"spread_too_wide:{spread_pts:.1f}")
        if view.liquidity.veto:
            reasons.append(f"liquidity_veto:{view.liquidity.veto_reason}")
        for tf in self.required_timeframes:
            if tf not in view.arrays or len(view.arrays[tf]["close"]) < 30:
                reasons.append(f"insufficient_data:{tf}")
        if view.session.is_rollover_window:
            reasons.append("rollover_window")
        return reasons

    # ---- to implement ---------------------------------------------------------

    def propose(self, view: MarketView) -> TradeProposal | None:
        raise NotImplementedError

    # ---- helpers ----------------------------------------------------------------

    def _mk(
        self,
        view: MarketView,
        direction: Direction,
        stop: float,
        target: float | None,
        confidence: float,
        uncertainty: float,
        evidence: list[Evidence],
        order_action: Action | None = None,
        entry: float | None = None,
    ) -> TradeProposal | None:
        """Build a validated proposal; returns None if RR below minimum."""
        ref = entry if entry is not None else (
            view.tick.ask if direction == Direction.LONG else view.tick.bid
        )
        risk = abs(ref - stop)
        if risk <= 0:
            return None
        if target is not None:
            rr = abs(target - ref) / risk
            if rr < self.min_rr:
                return None
        regime = view.regime.get(view.execution_tf)
        action = order_action or (Action.OPEN_LONG if direction == Direction.LONG else Action.OPEN_SHORT)
        return TradeProposal(
            envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                   ts_utc=view.ts, latency_ms=self.latency_p50_ms),
            proposal_id=new_uuid(),
            strategy_id=self.strategy_id,
            symbol=view.symbol,
            timeframe=view.execution_tf,
            direction=direction,
            order_action=action,
            entry_price=entry,
            stop_price=stop,
            target_price=target,
            expiry_s=self.signal_ttl_s,
            signal_bar_time=view.bar_time(),
            confidence=min(max(confidence, 0.0), 1.0),
            uncertainty=min(max(uncertainty, 0.0), 1.0),
            expected_holding_s=self.expected_holding_s,
            max_acceptable_spread_points=self.max_spread_points,
            regime_context=regime.label if regime else RegimeLabel.UNKNOWN,
            session_context=view.session.session,
            evidence=evidence,
        )

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base.update(
            {
                "compatible_symbols": sorted(self.compatible_symbols) if self.compatible_symbols else "ALL",
                "compatible_sessions": sorted(s.value for s in self.compatible_sessions)
                if self.compatible_sessions else "ALL",
                "compatible_regimes": sorted(r.value for r in self.compatible_regimes),
                "required_timeframes": list(self.required_timeframes),
                "max_spread_points": self.max_spread_points,
                "cost_sensitivity": self.cost_sensitivity,
                "expected_holding_s": self.expected_holding_s,
                "min_rr": self.min_rr,
            }
        )
        return base

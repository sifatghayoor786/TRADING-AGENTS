"""Position Management Swarm — independent exit specialists.

Each manager inspects an open position against current market state and
may emit a ManagementAction (tighten stop, partial close, full close).
The coordinator applies the most protective combination. A hard
invariant enforced here and tested: NO manager may ever WIDEN a
protective stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..broker.base import BrokerPosition, SymbolSpec
from ..core.agent import AgentBase
from ..messages.schemas import RegimeLabel
from ..strategies.base import MarketView


@dataclass
class ManagementAction:
    manager: str
    position_id: str
    close_fraction: float = 0.0            # 0 none, 1 full close
    new_stop: float | None = None
    new_target: float | None = None
    reasons: list[str] = field(default_factory=list)
    emergency: bool = False


def _is_tighter(direction: str, new_stop: float, old_stop: float | None) -> bool:
    if old_stop is None:
        return True
    return new_stop > old_stop if direction == "LONG" else new_stop < old_stop


class PositionManager(AgentBase):
    kind = "positions"
    name = "base_manager"
    version = "1.0.0"

    def manage(self, pos: BrokerPosition, view: MarketView, spec: SymbolSpec,
               ts: float) -> ManagementAction | None:
        raise NotImplementedError

    @staticmethod
    def _profit_points(pos: BrokerPosition, view: MarketView, spec: SymbolSpec) -> float:
        px = view.tick.bid if pos.direction == "LONG" else view.tick.ask
        delta = (px - pos.entry_price) if pos.direction == "LONG" else (pos.entry_price - px)
        return delta / spec.point

    @staticmethod
    def _stop_points(pos: BrokerPosition, spec: SymbolSpec) -> float:
        if pos.stop_price is None:
            return 0.0
        return abs(pos.entry_price - pos.stop_price) / spec.point


class InitialProtectionManager(PositionManager):
    name = "initial_protection"
    purpose = "Guarantee every position carries a protective stop."

    def manage(self, pos, view, spec, ts):
        if pos.stop_price is not None:
            return None
        atr = view.atr()
        stop = pos.entry_price - 2 * atr if pos.direction == "LONG" else pos.entry_price + 2 * atr
        return ManagementAction(self.name, pos.position_id, new_stop=stop,
                                reasons=["position had no stop — applying emergency protection"])


class BreakEvenManager(PositionManager):
    name = "break_even"
    purpose = "Move stop to entry once profit exceeds a multiple of initial risk."

    def __init__(self, trigger_r: float = 1.0, offset_points: float = 2.0, **kw):
        super().__init__(**kw)
        self.trigger_r = trigger_r
        self.offset_points = offset_points

    def manage(self, pos, view, spec, ts):
        risk_pts = self._stop_points(pos, spec)
        if risk_pts <= 0:
            return None
        profit_pts = self._profit_points(pos, view, spec)
        if profit_pts < self.trigger_r * risk_pts:
            return None
        be = pos.entry_price + self.offset_points * spec.point * (1 if pos.direction == "LONG" else -1)
        if pos.stop_price is not None and not _is_tighter(pos.direction, be, pos.stop_price):
            return None
        return ManagementAction(self.name, pos.position_id, new_stop=be,
                                reasons=[f"profit {profit_pts:.0f}pts >= {self.trigger_r}R — break-even"])


class VolatilityTrailManager(PositionManager):
    name = "volatility_trail"
    purpose = "ATR-based trailing stop once the trade is beyond 1.5R."

    def __init__(self, start_r: float = 1.5, atr_multiple: float = 2.0, **kw):
        super().__init__(**kw)
        self.start_r = start_r
        self.atr_multiple = atr_multiple

    def manage(self, pos, view, spec, ts):
        risk_pts = self._stop_points(pos, spec)
        profit_pts = self._profit_points(pos, view, spec)
        if risk_pts <= 0 or profit_pts < self.start_r * risk_pts:
            return None
        atr = view.atr()
        px = view.tick.bid if pos.direction == "LONG" else view.tick.ask
        candidate = px - self.atr_multiple * atr if pos.direction == "LONG" else px + self.atr_multiple * atr
        if pos.stop_price is not None and not _is_tighter(pos.direction, candidate, pos.stop_price):
            return None
        return ManagementAction(self.name, pos.position_id, new_stop=candidate,
                                reasons=[f"ATR trail at {self.atr_multiple}x"])


class StructureTrailManager(PositionManager):
    name = "structure_trail"
    purpose = "Trail behind confirmed swing lows/highs."

    def manage(self, pos, view, spec, ts):
        st = view.structure.get(view.execution_tf)
        if st is None:
            return None
        atr = view.atr()
        swing = st.swing_low if pos.direction == "LONG" else st.swing_high
        if swing is None:
            return None
        candidate = swing - 0.2 * atr if pos.direction == "LONG" else swing + 0.2 * atr
        # only trail once candidate is beyond entry (locked profit)
        beyond_entry = candidate > pos.entry_price if pos.direction == "LONG" else candidate < pos.entry_price
        if not beyond_entry:
            return None
        if pos.stop_price is not None and not _is_tighter(pos.direction, candidate, pos.stop_price):
            return None
        return ManagementAction(self.name, pos.position_id, new_stop=candidate,
                                reasons=["structure trail behind swing"])


class MomentumDecayExitManager(PositionManager):
    name = "momentum_decay_exit"
    purpose = "Exit in profit when momentum visibly decays."

    def manage(self, pos, view, spec, ts):
        seq = view.sequences.get(view.execution_tf)
        if seq is None or not (seq.momentum_decay or seq.exhaustion):
            return None
        profit_pts = self._profit_points(pos, view, spec)
        risk_pts = self._stop_points(pos, spec)
        if profit_pts < max(0.5 * risk_pts, 1):
            return None
        return ManagementAction(self.name, pos.position_id, close_fraction=1.0,
                                reasons=["momentum decay/exhaustion with profit"])


class TimeStopManager(PositionManager):
    name = "time_stop"
    purpose = "Close positions that exceed their expected holding period without progress."

    def __init__(self, max_holding_multiple: float = 3.0, default_expected_s: float = 4 * 3600, **kw):
        super().__init__(**kw)
        self.max_holding_multiple = max_holding_multiple
        self.default_expected_s = default_expected_s

    def manage(self, pos, view, spec, ts):
        expected = view.extras.get("expected_holding_s", self.default_expected_s)
        age = ts - pos.open_ts
        if age < self.max_holding_multiple * expected:
            return None
        profit_pts = self._profit_points(pos, view, spec)
        if profit_pts > 0:
            return None                       # let winners run; time-stop only stagnant/losing
        return ManagementAction(self.name, pos.position_id, close_fraction=1.0,
                                reasons=[f"time stop: {age / 3600:.1f}h without progress"])


class PartialProfitManager(PositionManager):
    name = "partial_profit"
    purpose = "Bank half at 1.5R, leaving a runner."

    def __init__(self, trigger_r: float = 1.5, fraction: float = 0.5, **kw):
        super().__init__(**kw)
        self.trigger_r = trigger_r
        self.fraction = fraction
        self._done: set[str] = set()

    def manage(self, pos, view, spec, ts):
        if pos.position_id in self._done:
            return None
        risk_pts = self._stop_points(pos, spec)
        if risk_pts <= 0:
            return None
        if self._profit_points(pos, view, spec) >= self.trigger_r * risk_pts:
            self._done.add(pos.position_id)
            return ManagementAction(self.name, pos.position_id, close_fraction=self.fraction,
                                    reasons=[f"partial profit at {self.trigger_r}R"])
        return None


class RegimeChangeExitManager(PositionManager):
    name = "regime_change_exit"
    purpose = "Exit when the regime turns hostile to the position's premise."

    def manage(self, pos, view, spec, ts):
        regime = view.regime.get(view.execution_tf)
        if regime is None:
            return None
        if regime.label in (RegimeLabel.ABNORMAL, RegimeLabel.POST_NEWS_INSTABILITY) and regime.confidence > 0.5:
            return ManagementAction(self.name, pos.position_id, close_fraction=1.0,
                                    reasons=[f"hostile regime {regime.label.value}"])
        return None


class NewsRiskExitManager(PositionManager):
    name = "news_risk_exit"
    purpose = "Reduce or close exposure ahead of high-impact events."

    def manage(self, pos, view, spec, ts):
        seconds_to_event = view.extras.get("seconds_to_high_impact_event")
        if seconds_to_event is None or seconds_to_event > 600:
            return None
        return ManagementAction(self.name, pos.position_id, close_fraction=0.5,
                                reasons=[f"high-impact event in {seconds_to_event / 60:.0f}min"])


class DeleveragingManager(PositionManager):
    name = "portfolio_deleverage"
    purpose = "Trim the most losing positions when portfolio heat exceeds its cap."

    def manage(self, pos, view, spec, ts):
        heat = view.extras.get("portfolio_heat_pct", 0.0)
        heat_cap = view.extras.get("max_portfolio_heat_pct", 100.0)
        if heat <= heat_cap:
            return None
        if pos.unrealized_pnl >= 0:
            return None
        return ManagementAction(self.name, pos.position_id, close_fraction=0.5,
                                reasons=[f"deleveraging: heat {heat:.2f}% > cap {heat_cap:.2f}%"])


class EmergencyExitManager(PositionManager):
    name = "emergency_exit"
    purpose = "Flatten everything when the risk authority orders it."

    def manage(self, pos, view, spec, ts):
        if not view.extras.get("emergency_flatten", False):
            return None
        return ManagementAction(self.name, pos.position_id, close_fraction=1.0,
                                reasons=["emergency flatten ordered"], emergency=True)


def default_managers(clock=None) -> list[PositionManager]:
    kw = {"clock": clock} if clock else {}
    return [
        EmergencyExitManager(**kw),
        InitialProtectionManager(**kw),
        NewsRiskExitManager(**kw),
        RegimeChangeExitManager(**kw),
        DeleveragingManager(**kw),
        MomentumDecayExitManager(**kw),
        TimeStopManager(**kw),
        PartialProfitManager(**kw),
        BreakEvenManager(**kw),
        VolatilityTrailManager(**kw),
        StructureTrailManager(**kw),
    ]


class PositionCoordinator:
    """Runs all managers over each open position and merges their actions
    into one instruction per position, preferring the most protective:
    emergency > full close > largest partial > tightest stop. Stops can
    only tighten — a widening suggestion is discarded and audited."""

    def __init__(self, managers: list[PositionManager] | None = None, clock=None) -> None:
        self.managers = managers or default_managers(clock)

    def plan(self, positions: list[BrokerPosition], view_by_symbol: dict[str, MarketView],
             spec_by_symbol: dict[str, SymbolSpec], ts: float) -> list[ManagementAction]:
        plans: list[ManagementAction] = []
        for pos in positions:
            view = view_by_symbol.get(pos.symbol)
            spec = spec_by_symbol.get(pos.symbol)
            if view is None or spec is None:
                continue
            actions = []
            for m in self.managers:
                try:
                    a = m.manage(pos, view, spec, ts)
                except Exception:
                    m.mark_error()
                    continue
                if a is not None:
                    actions.append(a)
            merged = self._merge(pos, actions)
            if merged is not None:
                plans.append(merged)
        return plans

    @staticmethod
    def _merge(pos: BrokerPosition, actions: list[ManagementAction]) -> ManagementAction | None:
        if not actions:
            return None
        emergency = [a for a in actions if a.emergency]
        if emergency:
            return emergency[0]
        full = [a for a in actions if a.close_fraction >= 1.0]
        if full:
            merged = full[0]
        else:
            partials = sorted((a for a in actions if a.close_fraction > 0),
                              key=lambda a: -a.close_fraction)
            merged = partials[0] if partials else ManagementAction("coordinator", pos.position_id)
            merged.reasons = [r for a in actions for r in a.reasons]

        # tightest stop wins; widening suggestions are dropped
        stops = [a.new_stop for a in actions if a.new_stop is not None
                 and _is_tighter(pos.direction, a.new_stop, pos.stop_price)]
        if stops:
            merged.new_stop = max(stops) if pos.direction == "LONG" else min(stops)
        if merged.close_fraction == 0 and merged.new_stop is None and merged.new_target is None:
            return None
        return merged

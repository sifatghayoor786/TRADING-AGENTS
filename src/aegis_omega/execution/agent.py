"""Execution Agent.

Owns the final gate between a Decision and the broker. Immediately
before submission it revalidates signal age, price drift, spread,
market status, margin, stop distance and risk authorization; enforces
idempotency through the ledger's unique order index; records every
broker response; and reconciles broker state after restarts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..broker.base import BrokerAdapter
from ..core.agent import AgentBase
from ..core.logging import get_logger
from ..database.ledger import Ledger
from ..messages.schemas import Action, Decision, Direction, OrderRequest, OrderResultMsg

log = get_logger(__name__)

_ACTION_DIRECTION = {
    Action.OPEN_LONG: Direction.LONG,
    Action.OPEN_SHORT: Direction.SHORT,
    Action.PLACE_BUY_LIMIT: Direction.LONG,
    Action.PLACE_BUY_STOP: Direction.LONG,
    Action.PLACE_SELL_LIMIT: Direction.SHORT,
    Action.PLACE_SELL_STOP: Direction.SHORT,
}


@dataclass
class PreTradeCheck:
    ok: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class ReconciliationReport:
    broker_positions: int = 0
    ledger_open_orders: int = 0
    orphan_broker_positions: list[str] = field(default_factory=list)
    unresolved_orders: list[str] = field(default_factory=list)
    resolved_orders: list[str] = field(default_factory=list)


class ExecutionAgent(AgentBase):
    kind = "execution"
    name = "mt5_execution"
    version = "1.2.0"
    purpose = "Pre-trade revalidation, idempotent order submission, reconciliation and recovery."

    def __init__(self, adapter: BrokerAdapter, ledger: Ledger,
                 max_signal_age_s: float = 300.0,
                 max_price_drift_atr: float = 1.0,
                 magic: int = 902_501, **kw) -> None:
        super().__init__(**kw)
        self.adapter = adapter
        self.ledger = ledger
        self.max_signal_age_s = max_signal_age_s
        self.max_price_drift_atr = max_price_drift_atr
        self.magic = magic

    # ------------------------------------------------------------------ #
    # Pre-trade revalidation                                              #
    # ------------------------------------------------------------------ #

    def pre_trade_check(self, decision: Decision, ts: float, atr: float,
                        signal_price: float | None = None,
                        max_spread_points: float | None = None,
                        risk_approved: bool = True) -> PreTradeCheck:
        reasons: list[str] = []

        if decision.action not in _ACTION_DIRECTION:
            reasons.append(f"non-executable action {decision.action.value}")
            return PreTradeCheck(False, reasons)
        if not risk_approved or decision.risk_status != "APPROVED":
            reasons.append("risk authorization missing")
        age = ts - decision.envelope.ts_utc
        if age > min(self.max_signal_age_s, decision.expiry_s):
            reasons.append(f"stale signal: {age:.0f}s old")
        if decision.volume <= 0:
            reasons.append("zero volume")

        tick = self.adapter.tick(decision.symbol)
        spec = self.adapter.symbol_spec(decision.symbol)
        if tick is None or spec is None:
            reasons.append("market unavailable (no tick or spec)")
            return PreTradeCheck(False, reasons)
        if not spec.trade_allowed:
            reasons.append("symbol trading disabled")

        spread_points = (tick.ask - tick.bid) / spec.point
        if max_spread_points is not None and spread_points > max_spread_points:
            reasons.append(f"spread {spread_points:.1f}pts over limit {max_spread_points:.1f}")

        if signal_price is not None and atr > 0:
            drift = abs(tick.mid - signal_price)
            if drift > self.max_price_drift_atr * atr:
                reasons.append(f"price drifted {drift / atr:.2f} ATR since signal")

        if decision.stop_price is not None:
            direction = _ACTION_DIRECTION[decision.action]
            ref = decision.entry_price or (tick.ask if direction == Direction.LONG else tick.bid)
            if direction == Direction.LONG and decision.stop_price >= ref:
                reasons.append("long stop above entry")
            if direction == Direction.SHORT and decision.stop_price <= ref:
                reasons.append("short stop below entry")
            if spec.stops_level_points > 0 and abs(ref - decision.stop_price) < spec.stops_level_points * spec.point:
                reasons.append("stop inside broker minimum distance")

        acct = self.adapter.account()
        if acct.margin_free <= 0:
            reasons.append("no free margin")

        return PreTradeCheck(not reasons, reasons)

    # ------------------------------------------------------------------ #
    # Submission                                                          #
    # ------------------------------------------------------------------ #

    def execute(self, decision: Decision, ts: float, atr: float = 0.0,
                signal_price: float | None = None,
                max_spread_points: float | None = None) -> OrderResultMsg:
        t0 = time.monotonic()
        check = self.pre_trade_check(decision, ts, atr, signal_price, max_spread_points)
        if not check.ok:
            self.ledger.record_event("execution_blocked", self.agent_id,
                                     {"decision_id": decision.decision_id, "reasons": check.reasons}, ts)
            self.observe_latency(t0)
            return OrderResultMsg(idempotency_key=decision.idempotency_key, accepted=False,
                                  retcode=-2, retcode_text="pre-trade check failed: " + "; ".join(check.reasons))

        request = OrderRequest(
            idempotency_key=decision.idempotency_key,
            decision_id=decision.decision_id,
            symbol=decision.symbol,
            action=decision.action,
            direction=_ACTION_DIRECTION[decision.action],
            volume=decision.volume,
            entry_price=decision.entry_price,
            stop_price=decision.stop_price,
            target_price=decision.target_price,
            magic=self.magic,
            comment=(decision.strategy_id or "AEGIS")[:24],
            created_ts=ts,
            expiry_s=decision.expiry_s,
        )

        # Idempotency: the ledger unique index is authoritative.
        if not self.ledger.try_record_order(ts, request):
            self.observe_latency(t0)
            self.mark_success()
            return OrderResultMsg(idempotency_key=decision.idempotency_key, accepted=False,
                                  retcode=-3, retcode_text="duplicate order prevented (idempotency key)")

        try:
            result = self.adapter.submit(request)
        except Exception as exc:
            self.ledger.update_order_status(request.idempotency_key, "ERROR")
            self.ledger.record_event("execution_error", self.agent_id,
                                     {"idempotency_key": request.idempotency_key, "error": str(exc)}, ts)
            self.mark_error()
            self.observe_latency(t0)
            return OrderResultMsg(idempotency_key=request.idempotency_key, accepted=False,
                                  retcode=-4, retcode_text=f"adapter exception: {exc}")

        self.ledger.record_broker_response(ts, result)
        if result.accepted:
            self.ledger.update_order_status(request.idempotency_key, "FILLED" if result.fill_price else "SUBMITTED")
            if result.fill_price is not None:
                self.ledger.record_fill(ts, result)
        else:
            self.ledger.update_order_status(request.idempotency_key, "REJECTED")
        self.mark_success()
        self.observe_latency(t0)
        return result

    # ------------------------------------------------------------------ #
    # Reconciliation & restart recovery                                   #
    # ------------------------------------------------------------------ #

    def reconcile(self, ts: float) -> ReconciliationReport:
        """After a crash/restart: match ledger order intents against broker
        state. Orders stuck in SUBMITTING with no broker evidence are marked
        UNRESOLVED (never blindly resubmitted); broker positions with our
        magic but no ledger order are flagged as orphans for the operator."""
        report = ReconciliationReport()
        positions = self.adapter.positions()
        report.broker_positions = len(positions)

        stuck = self.ledger.open_order_keys()
        report.ledger_open_orders = len(stuck)
        responses = {
            r["idempotency_key"]
            for r in self.ledger.query("SELECT DISTINCT idempotency_key FROM broker_responses WHERE accepted=1")
        }
        for key in stuck:
            if key in responses:
                self.ledger.update_order_status(key, "SUBMITTED")
                report.resolved_orders.append(key)
            else:
                self.ledger.update_order_status(key, "UNRESOLVED")
                report.unresolved_orders.append(key)

        known_fills = {
            r["position_id"]
            for r in self.ledger.query("SELECT DISTINCT position_id FROM fills WHERE position_id IS NOT NULL")
        }
        for p in positions:
            if p.magic == self.magic and p.position_id not in known_fills:
                report.orphan_broker_positions.append(p.position_id)

        self.ledger.record_event("reconciliation", self.agent_id, {
            "broker_positions": report.broker_positions,
            "unresolved_orders": report.unresolved_orders,
            "orphan_positions": report.orphan_broker_positions,
        }, ts)
        return report

    def emergency_close_all(self, ts: float) -> list[OrderResultMsg]:
        results = []
        for p in self.adapter.positions():
            if p.magic != self.magic:
                continue      # never touch positions we did not open
            res = self.adapter.close_position(p.position_id)
            results.append(res)
            self.ledger.record_event("emergency_close", self.agent_id,
                                     {"position_id": p.position_id, "accepted": res.accepted}, ts)
        for o in self.adapter.pending_orders():
            if o.magic == self.magic:
                self.adapter.cancel_order(o.order_id)
        return results

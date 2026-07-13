"""Supreme Trade Supervisor.

The single point where a candidate becomes an actionable Decision. Takes
the debate record and the Risk Authority's verdict and deterministically
emits exactly one action with full machine-readable provenance. The
supervisor never overrides a risk veto or a fatal debate objection.
"""

from __future__ import annotations

import time

from ..core.agent import AgentBase
from ..core.ids import idempotency_key, new_uuid
from ..messages.schemas import Action, DebateRecord, Decision, AgentEnvelope, RiskVerdict


class SupremeTradeSupervisor(AgentBase):
    kind = "supervisor"
    name = "supreme"
    version = "1.2.0"
    purpose = "Deterministic final ruling combining debate consensus and risk authorization."

    def __init__(self, min_confidence: float = 0.55, max_uncertainty: float = 0.4, **kw) -> None:
        super().__init__(**kw)
        self.min_confidence = min_confidence
        self.max_uncertainty = max_uncertainty

    def decide(self, debate: DebateRecord, risk: RiskVerdict | None, ts: float) -> Decision:
        t0 = time.monotonic()
        proposal = debate.proposal
        consensus = debate.consensus

        supporting = [a.agent_id for a in consensus.arguments if a.score > 0]
        supporting.append(proposal.strategy_id)
        opposing = [a.agent_id for a in consensus.arguments if a.score < 0]

        key = idempotency_key(
            proposal.symbol, proposal.order_action.value, proposal.strategy_id,
            proposal.signal_bar_time, proposal.direction.value,
        )

        def reject(reason: str, risk_status: str) -> Decision:
            latency = self.observe_latency(t0)
            self.mark_success()
            return Decision(
                envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                       ts_utc=ts, latency_ms=latency),
                decision_id=new_uuid(), idempotency_key=key,
                action=Action.REJECT, symbol=proposal.symbol,
                confidence=proposal.confidence, uncertainty=proposal.uncertainty,
                supporting_agents=supporting, opposing_agents=opposing,
                vetoes=(risk.veto_reasons if risk else []) + consensus.fatal_objections,
                risk_status=risk_status, execution_status="NOT_SUBMITTED",
                rejection_reason=reason, proposal_id=proposal.proposal_id,
                strategy_id=proposal.strategy_id, signal_bar_time=proposal.signal_bar_time,
            )

        if not consensus.approve:
            reason = ("fatal objections: " + "; ".join(consensus.fatal_objections)
                      if consensus.fatal_objections
                      else f"consensus score {consensus.weighted_score:.3f} below threshold")
            return reject(reason, "UNCHECKED")
        if proposal.confidence < self.min_confidence:
            return reject(f"confidence {proposal.confidence:.2f} < {self.min_confidence}", "UNCHECKED")
        if proposal.uncertainty > self.max_uncertainty:
            return reject(f"uncertainty {proposal.uncertainty:.2f} > {self.max_uncertainty}", "UNCHECKED")
        if risk is None:
            return reject("no risk verdict supplied", "MISSING")
        if not risk.approved:
            return reject("risk authority veto: " + "; ".join(risk.veto_reasons), "VETOED")

        latency = self.observe_latency(t0)
        self.mark_success()
        return Decision(
            envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                   ts_utc=ts, latency_ms=latency),
            decision_id=new_uuid(), idempotency_key=key,
            action=proposal.order_action, symbol=proposal.symbol,
            volume=risk.volume, entry_price=proposal.entry_price,
            stop_price=proposal.stop_price, target_price=proposal.target_price,
            expiry_s=proposal.expiry_s, confidence=proposal.confidence,
            uncertainty=proposal.uncertainty, supporting_agents=supporting,
            opposing_agents=opposing, vetoes=[], risk_status="APPROVED",
            execution_status="PENDING", rejection_reason="",
            proposal_id=proposal.proposal_id, strategy_id=proposal.strategy_id,
            signal_bar_time=proposal.signal_bar_time,
        )

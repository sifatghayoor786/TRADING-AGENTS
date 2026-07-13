"""Debate and Consensus Engine.

Not a majority vote: each strategy's voice is weighted by its validated
historical reliability in the CURRENT context (symbol, regime, session),
estimated as a Beta-posterior mean over recorded outcomes with a
skeptical prior. Fatal objections from Opposition or Critic veto the
candidate regardless of score. Transaction cost is compared against the
proposal's expected edge and can also veto.
"""

from __future__ import annotations

import time
from typing import Protocol

from ..core.agent import AgentBase
from ..messages.schemas import (
    AgentEnvelope,
    ConsensusResult,
    DebateArgument,
    DebateRecord,
    ExposureReport,
    TradeProposal,
)
from ..strategies.base import MarketView
from .agents import AdversarialCriticAgent, OppositionAgent, ProponentAgent


class ReliabilityProvider(Protocol):
    def outcomes(self, strategy_id: str, symbol: str, regime: str, session: str) -> tuple[int, int]:
        """Return (wins, losses) recorded for this context."""
        ...


class NullReliability:
    def outcomes(self, strategy_id: str, symbol: str, regime: str, session: str) -> tuple[int, int]:
        return (0, 0)


def beta_reliability(wins: int, losses: int, prior_a: float = 3.0, prior_b: float = 3.0) -> float:
    """Posterior mean of win propensity under Beta(prior_a, prior_b)."""
    return (wins + prior_a) / (wins + losses + prior_a + prior_b)


class ConsensusEngine(AgentBase):
    kind = "debate"
    name = "consensus"
    version = "1.2.0"
    purpose = "Reliability-weighted evidence aggregation with fatal-objection and cost vetoes."

    def __init__(
        self,
        reliability: ReliabilityProvider | None = None,
        approve_threshold: float = 0.25,
        max_cost_ratio: float = 0.35,
        **kw,
    ) -> None:
        super().__init__(**kw)
        self.reliability = reliability or NullReliability()
        self.approve_threshold = approve_threshold
        self.max_cost_ratio = max_cost_ratio
        self.proponent = ProponentAgent(clock=self.clock)
        self.opposition = OppositionAgent(clock=self.clock)
        self.critic = AdversarialCriticAgent(clock=self.clock)

    def debate(
        self,
        proposal: TradeProposal,
        view: MarketView,
        exposure: ExposureReport | None = None,
        news_blocked: bool = False,
        same_direction_proposals: int = 0,
        sample_size: int | None = None,
    ) -> DebateRecord:
        t0 = time.monotonic()

        support = self.proponent.argue(proposal, view)
        oppose = self.opposition.argue(
            proposal, view, exposure=exposure, news_blocked=news_blocked, sample_size=sample_size
        )
        critic = self.critic.argue(proposal, view, same_direction_proposals=same_direction_proposals)

        wins, losses = self.reliability.outcomes(
            proposal.strategy_id, proposal.symbol,
            proposal.regime_context.value, proposal.session_context.value,
        )
        reliability_w = beta_reliability(wins, losses)
        # Map reliability 0.5 -> 1.0 multiplier; 0.3 -> 0.6; 0.7 -> 1.4
        reliability_mult = max(0.2, reliability_w / 0.5)

        # ---- transaction cost vs edge ---------------------------------------
        spread_pts = (view.tick.ask - view.tick.bid) / view.point
        slippage_pts = view.liquidity.slippage_risk_points
        cost_pts = spread_pts + slippage_pts
        ref = proposal.entry_price or view.tick.mid
        edge_pts = (
            abs(proposal.target_price - ref) / view.point if proposal.target_price is not None
            else view.atr(proposal.timeframe) / view.point
        )
        cost_ratio = cost_pts / edge_pts if edge_pts > 0 else 1.0

        weighted = support.score * reliability_mult + oppose.score + critic.score

        fatal_objections: list[str] = []
        if oppose.fatal:
            fatal_objections.extend(oppose.reasons)
        if critic.fatal:
            fatal_objections.extend(critic.reasons)
        if cost_ratio > self.max_cost_ratio:
            fatal_objections.append(
                f"cost_ratio {cost_ratio:.2f} exceeds {self.max_cost_ratio} — edge below total cost"
            )

        approve = weighted >= self.approve_threshold and not fatal_objections

        consensus = ConsensusResult(
            proposal_id=proposal.proposal_id,
            approve=approve,
            weighted_score=round(weighted, 4),
            support_score=round(support.score, 4),
            oppose_score=round(oppose.score, 4),
            critic_score=round(critic.score, 4),
            reliability_weight=round(reliability_w, 4),
            fatal_objections=fatal_objections,
            arguments=[support, oppose, critic],
        )
        latency = self.observe_latency(t0)
        self.mark_success()
        return DebateRecord(
            envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                   ts_utc=view.ts, latency_ms=latency),
            proposal=proposal,
            consensus=consensus,
            cost_estimate_points=round(cost_pts, 2),
            edge_estimate_points=round(edge_pts, 2),
            cost_ratio=round(cost_ratio, 4),
        )

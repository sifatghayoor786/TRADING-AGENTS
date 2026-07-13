"""Debate agents: Proponent, Opposition and Adversarial Critic.

The Proponent assembles the strongest structured case FOR a candidate.
The Opposition runs systematic invalidation checks. The Critic assumes
the trade is wrong and probes for failure modes the Opposition's
checklist does not cover. All three emit typed DebateArguments.
"""

from __future__ import annotations

import numpy as np

from ..core.agent import AgentBase
from ..messages.schemas import (
    DebateArgument,
    Direction,
    Evidence,
    ExposureReport,
    RegimeLabel,
    TradeProposal,
)
from ..strategies.base import MarketView


class ProponentAgent(AgentBase):
    kind = "debate"
    name = "proponent"
    version = "1.1.0"
    purpose = "Build the strongest structured evidence case in favour of a candidate."

    def argue(self, proposal: TradeProposal, view: MarketView) -> DebateArgument:
        evidence: list[Evidence] = [e for e in proposal.evidence if e.direction == "supports"]
        score = 0.0
        reasons: list[str] = []

        # Strategy's own supporting evidence, weighted.
        score += sum(e.weight for e in evidence) * 0.15

        # Regime compatibility strengthens the case.
        regime = view.regime.get(proposal.timeframe)
        if regime is not None and regime.label == proposal.regime_context:
            score += 0.3 * regime.confidence
            evidence.append(Evidence(key="regime_confirmed", value=regime.label.value,
                                     direction="supports", weight=regime.confidence))

        # Multi-timeframe agreement.
        ctx = view.structure.get(view.context_tf)
        want = 1 if proposal.direction == Direction.LONG else -1
        if ctx is not None and ctx.trend_direction == want:
            score += 0.4
            evidence.append(Evidence(key="htf_alignment", value=True, direction="supports"))
            reasons.append("higher-timeframe trend agrees")

        # Reward-to-risk quality.
        if proposal.target_price is not None:
            ref = proposal.entry_price or view.tick.mid
            risk = abs(ref - proposal.stop_price)
            rr = abs(proposal.target_price - ref) / risk if risk > 0 else 0.0
            score += min(rr / 2.0, 0.6)
            evidence.append(Evidence(key="reward_to_risk", value=round(rr, 2), direction="supports"))

        # Confidence itself contributes, discounted by uncertainty.
        score += proposal.confidence * (1.0 - proposal.uncertainty) * 0.5

        self.mark_success()
        return DebateArgument(agent_id=self.agent_id, stance="support",
                              score=round(score, 4), evidence=evidence, reasons=reasons)


class OppositionAgent(AgentBase):
    kind = "debate"
    name = "opposition"
    version = "1.1.0"
    purpose = "Systematically attempt to invalidate every candidate trade."

    def __init__(self, max_signal_age_s: float = 300.0, min_rr: float = 1.0,
                 max_correlated_cluster: int = 3, **kw) -> None:
        super().__init__(**kw)
        self.max_signal_age_s = max_signal_age_s
        self.min_rr = min_rr
        self.max_correlated_cluster = max_correlated_cluster

    def argue(self, proposal: TradeProposal, view: MarketView,
              exposure: ExposureReport | None = None,
              news_blocked: bool = False,
              model_confidence_unstable: bool = False,
              sample_size: int | None = None) -> DebateArgument:
        evidence: list[Evidence] = []
        reasons: list[str] = []
        score = 0.0
        fatal = False

        def hit(key: str, value, weight: float, reason: str, is_fatal: bool = False):
            nonlocal score, fatal
            evidence.append(Evidence(key=key, value=value, direction="opposes", weight=weight))
            reasons.append(reason)
            score += weight
            if is_fatal:
                fatal = True

        tf = proposal.timeframe
        regime = view.regime.get(tf)
        want = 1 if proposal.direction == Direction.LONG else -1

        # 1. Regime conflict
        if regime is not None and regime.label in (RegimeLabel.ABNORMAL, RegimeLabel.SPREAD_DISTORTED,
                                                   RegimeLabel.ILLIQUID, RegimeLabel.UNKNOWN):
            hit("regime_conflict", regime.label.value, 1.0, f"untradeable regime {regime.label.value}", True)

        # 2. Structural conflict
        st = view.structure.get(tf)
        if st is not None and st.trend_direction == -want and not st.choch:
            hit("structural_conflict", st.trend_direction, 0.6, "trading against intact structure")

        # 3. Weak reward-to-risk
        ref = proposal.entry_price or view.tick.mid
        risk = abs(ref - proposal.stop_price)
        if proposal.target_price is not None and risk > 0:
            rr = abs(proposal.target_price - ref) / risk
            if rr < self.min_rr:
                hit("weak_rr", round(rr, 2), 0.8, f"reward-to-risk {rr:.2f} below {self.min_rr}")

        # 4. Late entry / exhausted move
        if st is not None and st.trend_maturity > 0.8 and st.trend_direction == want:
            hit("late_entry", round(st.trend_maturity, 2), 0.5, "trend mature — late entry")
        seq = view.sequences.get(tf)
        if seq is not None and seq.exhaustion:
            hit("exhausted_move", True, 0.5, "exhaustion signature on last bar")

        # 5. Execution conditions
        if view.liquidity.veto:
            hit("execution_conditions", view.liquidity.veto_reason, 1.0,
                f"liquidity veto: {view.liquidity.veto_reason}", True)
        spread_pts = (view.tick.ask - view.tick.bid) / view.point
        if spread_pts > proposal.max_acceptable_spread_points:
            hit("spread_limit", round(spread_pts, 1), 1.0, "spread beyond strategy tolerance", True)

        # 6. Correlated exposure
        if exposure is not None:
            for cluster in exposure.correlated_clusters:
                if proposal.symbol in cluster and len(cluster) >= self.max_correlated_cluster:
                    hit("correlated_exposure", ",".join(cluster), 0.7,
                        f"symbol inside correlated cluster of {len(cluster)}")

        # 7. Event risk
        if news_blocked:
            hit("event_risk", True, 1.0, "high-impact event window", True)

        # 8. Stale signal
        age = view.ts - proposal.envelope.ts_utc
        if age > min(self.max_signal_age_s, proposal.expiry_s):
            hit("stale_signal", round(age, 1), 1.0, f"signal age {age:.0f}s exceeds TTL", True)

        # 9. Unstable model confidence
        if model_confidence_unstable:
            hit("model_confidence_unstable", True, 0.6, "model confidence drifting")

        # 10. Insufficient sample support
        if sample_size is not None and sample_size < 30:
            hit("insufficient_sample", sample_size, 0.4,
                f"only {sample_size} historical samples for this context")

        self.mark_success()
        return DebateArgument(agent_id=self.agent_id, stance="oppose",
                              score=-round(score, 4), evidence=evidence,
                              fatal=fatal, reasons=reasons)


class AdversarialCriticAgent(AgentBase):
    kind = "debate"
    name = "adversarial_critic"
    version = "1.1.0"
    purpose = "Assume the trade is wrong; hunt failure modes outside the opposition checklist."

    def argue(self, proposal: TradeProposal, view: MarketView,
              same_direction_proposals: int = 0) -> DebateArgument:
        evidence: list[Evidence] = []
        reasons: list[str] = []
        score = 0.0
        fatal = False

        tf = proposal.timeframe
        a = view.anatomy.get(tf)
        atr = view.atr(tf) if tf in view.anatomy else 0.0
        spread = view.tick.ask - view.tick.bid
        ref = proposal.entry_price or view.tick.mid
        risk = abs(ref - proposal.stop_price)

        def hit(key: str, value, weight: float, reason: str, is_fatal: bool = False):
            nonlocal score, fatal
            evidence.append(Evidence(key=key, value=value, direction="opposes", weight=weight))
            reasons.append(reason)
            score += weight
            if is_fatal:
                fatal = True

        # Failure mode: stop inside noise — spread + typical slippage eats the stop.
        noise_floor = 3.0 * spread + view.liquidity.slippage_risk_points * view.point
        if risk < noise_floor:
            hit("stop_inside_noise", round(risk / max(noise_floor, 1e-12), 2), 1.0,
                "stop distance within quote noise floor", True)

        # Failure mode: target unreachable within expected holding period.
        if proposal.target_price is not None and atr > 0:
            bars_available = max(proposal.expected_holding_s / self._tf_seconds(tf), 1)
            reachable = atr * np.sqrt(bars_available)          # diffusion bound
            needed = abs(proposal.target_price - ref)
            if needed > 2.0 * reachable:
                hit("target_unreachable", round(needed / reachable, 2), 0.8,
                    "target beyond realistic reach in holding window")

        # Failure mode: chasing — price already moved past the signal bar close.
        if a is not None and atr > 0:
            arrays = view.arrays[tf]
            signal_close = float(arrays["close"][-1])
            drift = abs(view.tick.mid - signal_close)
            if drift > 0.8 * atr:
                hit("price_drifted", round(drift / atr, 2), 0.7,
                    "price moved substantially since signal bar")

        # Failure mode: signal crowding — many strategies fired the same direction
        # simultaneously; these are one bet, not independent confirmation.
        if same_direction_proposals >= 4:
            hit("signal_crowding", same_direction_proposals, 0.4,
                f"{same_direction_proposals} simultaneous same-direction proposals")

        # Failure mode: session timing traps.
        if view.session.is_friday_close_window:
            hit("friday_close", True, 0.8, "position would carry weekend gap risk", True)
        if view.session.is_rollover_window:
            hit("rollover_spread_trap", True, 0.8, "rollover window spread distortion", True)

        # Failure mode: one-sided evidence — a proposal citing zero opposing
        # considerations has not been self-checked.
        if proposal.evidence and not any(e.direction == "opposes" for e in proposal.evidence):
            if proposal.confidence > 0.75:
                hit("overconfident_one_sided", proposal.confidence, 0.3,
                    "high confidence with zero cited counter-evidence")

        # Failure mode: uncertainty inconsistency.
        if proposal.confidence + proposal.uncertainty > 1.35:
            hit("confidence_uncertainty_inconsistent",
                round(proposal.confidence + proposal.uncertainty, 2), 0.4,
                "confidence and uncertainty jointly implausible")

        self.mark_success()
        return DebateArgument(agent_id=self.agent_id, stance="critic",
                              score=-round(score, 4), evidence=evidence,
                              fatal=fatal, reasons=reasons)

    @staticmethod
    def _tf_seconds(tf: str) -> float:
        from ..data.bars import TIMEFRAME_SECONDS
        return float(TIMEFRAME_SECONDS.get(tf, 300))

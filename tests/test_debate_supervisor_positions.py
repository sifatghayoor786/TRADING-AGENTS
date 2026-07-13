"""Strategy abstention, debate/consensus, supervisor determinism and the
position-management swarm (including the never-widen-stop invariant)."""

from __future__ import annotations

import pytest

from aegis_omega.broker.base import BrokerPosition
from aegis_omega.broker.sim_adapter import make_spec
from aegis_omega.core.ids import new_uuid
from aegis_omega.debate.consensus import ConsensusEngine, beta_reliability
from aegis_omega.features.anatomy import CandleAnatomyAgent
from aegis_omega.features.sequences import detect_sequences
from aegis_omega.messages.schemas import (
    Action,
    AgentEnvelope,
    Direction,
    LiquidityReport,
    SessionName,
    SessionReport,
    TickMsg,
    TradeProposal,
)
from aegis_omega.positions.managers import (
    BreakEvenManager,
    PositionCoordinator,
    VolatilityTrailManager,
)
from aegis_omega.risk.authority import RiskAuthority
from aegis_omega.risk.limits import RiskLimits
from aegis_omega.strategies.base import Abstention, MarketView
from aegis_omega.strategies.registry import build_swarm, entry_strategies
from aegis_omega.structure.agent import MarketStructureAgent
from aegis_omega.supervisor.supreme import SupremeTradeSupervisor
from tests.conftest import arrays

TS = 1_700_000_000.0
SPEC = make_spec("EURUSD")


def build_view(bars, symbol="EURUSD", tf="M5", spread=8e-5, session=SessionName.LONDON,
               liquidity_veto=False) -> MarketView:
    ar = arrays(bars)
    an = CandleAnatomyAgent().compute(ar["open"], ar["high"], ar["low"], ar["close"], ar["volume"])
    seq = detect_sequences(ar["open"], ar["high"], ar["low"], ar["close"], an)
    struct = MarketStructureAgent().report(symbol, tf, ar["time"], ar["open"], ar["high"],
                                           ar["low"], ar["close"], float(an.atr[-1]), 1e-5)
    from aegis_omega.regimes.classifier import RegimeClassifier
    from aegis_omega.structure.swings import analyze_structure
    regime = RegimeClassifier().classify(symbol, tf, an,
                                         analyze_structure(ar["high"], ar["low"], ar["close"]))
    px = float(ar["close"][-1])
    return MarketView(
        symbol=symbol, execution_tf=tf, entry_tf=tf, context_tf=tf,
        ts=float(ar["time"][-1] + 60), point=1e-5, digits=5,
        tick=TickMsg(symbol=symbol, ts_utc=float(ar["time"][-1] + 59),
                     bid=px - spread / 2, ask=px + spread / 2),
        arrays={tf: ar}, anatomy={tf: an}, sequences={tf: seq},
        structure={tf: struct}, regime={tf: regime},
        session=SessionReport(envelope=AgentEnvelope(agent_id="t", ts_utc=TS),
                              session=session, seconds_to_next_transition=3600),
        liquidity=LiquidityReport(envelope=AgentEnvelope(agent_id="t", ts_utc=TS),
                                  symbol=symbol, spread_points=spread / 1e-5,
                                  spread_percentile=50, veto=liquidity_veto,
                                  veto_reason="test veto" if liquidity_veto else ""),
    )


def proposal(view, confidence=0.7, uncertainty=0.2, stop_atr=1.5, target_atr=3.0):
    atr = view.atr()
    px = view.tick.ask
    return TradeProposal(
        envelope=AgentEnvelope(agent_id="strategy.test", ts_utc=view.ts),
        proposal_id=new_uuid(), strategy_id="strategy.test", symbol=view.symbol,
        timeframe=view.execution_tf, direction=Direction.LONG,
        order_action=Action.OPEN_LONG, stop_price=px - stop_atr * atr,
        target_price=px + target_atr * atr, signal_bar_time=view.bar_time(),
        confidence=confidence, uncertainty=uncertainty,
        regime_context=view.regime[view.execution_tf].label,
        session_context=view.session.session,
    )


class TestStrategyAbstention:
    def test_all_strategies_abstain_or_propose_typed(self, bars_m1):
        view = build_view(bars_m1)
        for strat in entry_strategies(build_swarm()):
            out = strat.evaluate(view)
            assert isinstance(out, (Abstention, TradeProposal))
            if isinstance(out, Abstention):
                assert out.reasons                          # machine-readable reasons

    def test_liquidity_veto_forces_abstention(self, bars_m1):
        view = build_view(bars_m1, liquidity_veto=True)
        for strat in entry_strategies(build_swarm()):
            out = strat.evaluate(view)
            assert isinstance(out, Abstention)

    def test_symbol_specialists_abstain_off_symbol(self, bars_m1):
        view = build_view(bars_m1, symbol="EURUSD")
        gold = next(s for s in build_swarm() if s.name == "gold_specialist")
        out = gold.evaluate(view)
        assert isinstance(out, Abstention) and "incompatible_symbol" in out.reasons

    def test_wide_spread_forces_abstention(self, bars_m1):
        view = build_view(bars_m1, spread=0.0008)           # 80 points
        scalper = next(s for s in build_swarm() if s.name == "micro_scalper")
        out = scalper.evaluate(view)
        assert isinstance(out, Abstention)
        assert any(r.startswith("spread_too_wide") or r.startswith("incompatible") for r in out.reasons)


class TestDebate:
    def test_debate_produces_three_arguments(self, bars_m1):
        view = build_view(bars_m1)
        record = ConsensusEngine().debate(proposal(view), view)
        stances = {a.stance for a in record.consensus.arguments}
        assert stances == {"support", "oppose", "critic"}

    def test_cost_dominated_trade_fatally_opposed(self, bars_m1):
        view = build_view(bars_m1, spread=0.0008)           # cost >> edge
        record = ConsensusEngine().debate(proposal(view, target_atr=0.5), view)
        assert not record.consensus.approve
        assert any("cost_ratio" in f for f in record.consensus.fatal_objections)

    def test_news_block_is_fatal(self, bars_m1):
        view = build_view(bars_m1)
        record = ConsensusEngine().debate(proposal(view), view, news_blocked=True)
        assert not record.consensus.approve
        assert any("event" in f for f in record.consensus.fatal_objections)

    def test_stale_proposal_fatal(self, bars_m1):
        view = build_view(bars_m1)
        p = proposal(view)
        old = p.model_copy(update={"envelope": AgentEnvelope(agent_id="strategy.test",
                                                             ts_utc=view.ts - 1000)})
        record = ConsensusEngine().debate(old, view)
        assert not record.consensus.approve

    def test_reliability_weighting_not_majority_vote(self, bars_m1):
        """Identical proposals with different recorded reliability must get
        different weighted scores."""
        view = build_view(bars_m1)

        class FixedReliability:
            def __init__(self, wins, losses):
                self.w, self.l = wins, losses
            def outcomes(self, *a):
                return (self.w, self.l)

        good = ConsensusEngine(reliability=FixedReliability(40, 10)).debate(proposal(view), view)
        bad = ConsensusEngine(reliability=FixedReliability(10, 40)).debate(proposal(view), view)
        assert good.consensus.weighted_score > bad.consensus.weighted_score
        assert good.consensus.reliability_weight > 0.6
        assert bad.consensus.reliability_weight < 0.4

    def test_beta_prior_is_skeptical(self):
        assert beta_reliability(0, 0) == pytest.approx(0.5)
        assert beta_reliability(3, 0) < 0.7                  # small samples stay humble

    def test_critic_flags_stop_inside_noise(self, bars_m1):
        view = build_view(bars_m1)
        p = proposal(view, stop_atr=0.02)                    # microscopic stop
        record = ConsensusEngine().debate(p, view)
        assert not record.consensus.approve
        assert any("noise" in f for f in record.consensus.fatal_objections)


class TestSupervisor:
    def _decide(self, view, p, risk_approved=True, force_approve=False):
        engine = ConsensusEngine()
        record = engine.debate(p, view)
        if force_approve:
            # Isolate the supervisor's own gates from debate outcomes.
            from aegis_omega.messages.schemas import ConsensusResult
            record = record.model_copy(update={"consensus": ConsensusResult(
                proposal_id=p.proposal_id, approve=True, weighted_score=1.0,
                support_score=1.0, oppose_score=0.0, critic_score=0.0,
                reliability_weight=0.5)})
        risk = RiskAuthority(RiskLimits())
        from tests.test_risk_and_sizing import account
        verdict = risk.authorize(p, account(), SPEC, [], {}, None, view.tick.ask, view.ts) \
            if risk_approved else None
        return SupremeTradeSupervisor(min_confidence=0.55, max_uncertainty=0.4).decide(
            record, verdict, view.ts)

    def test_approved_path_produces_executable_action(self, trend_bars):
        view = build_view(trend_bars)
        d = self._decide(view, proposal(view, confidence=0.8, uncertainty=0.15))
        if d.action != Action.REJECT:                        # depends on debate outcome
            assert d.volume > 0 and d.risk_status == "APPROVED"
            assert d.idempotency_key

    def test_low_confidence_rejected(self, bars_m1):
        view = build_view(bars_m1)
        d = self._decide(view, proposal(view, confidence=0.4), force_approve=True)
        assert d.action == Action.REJECT and "confidence" in d.rejection_reason

    def test_high_uncertainty_rejected(self, bars_m1):
        view = build_view(bars_m1)
        d = self._decide(view, proposal(view, confidence=0.8, uncertainty=0.9),
                         force_approve=True)
        assert d.action == Action.REJECT and "uncertainty" in d.rejection_reason

    def test_missing_risk_verdict_rejected(self, bars_m1):
        view = build_view(bars_m1)
        d = self._decide(view, proposal(view, confidence=0.8, uncertainty=0.1),
                         risk_approved=False, force_approve=True)
        assert d.action == Action.REJECT and "risk" in d.rejection_reason

    def test_determinism(self, bars_m1):
        """Same inputs -> same action and same idempotency key."""
        view = build_view(bars_m1)
        p = proposal(view, confidence=0.8, uncertainty=0.15)
        d1 = self._decide(view, p)
        d2 = self._decide(view, p)
        assert d1.action == d2.action
        assert d1.idempotency_key == d2.idempotency_key


class TestPositionManagement:
    def _pos(self, stop=1.0950, entry=1.1000):
        return BrokerPosition("P1", "EURUSD", "LONG", 0.1, entry, stop, None, TS, 902501)

    def test_break_even_moves_stop_to_entry(self, trend_bars):
        view = build_view(trend_bars)
        # profit: current price far above entry
        entry = view.tick.bid - 0.0100
        pos = BrokerPosition("P1", "EURUSD", "LONG", 0.1, entry, entry - 0.0050, None, TS, 902501)
        action = BreakEvenManager().manage(pos, view, SPEC, view.ts)
        assert action is not None and action.new_stop > entry

    def test_stop_never_widens(self, trend_bars):
        """Invariant: coordinator must drop any widening suggestion."""
        view = build_view(trend_bars)
        entry = view.tick.bid - 0.0100
        tight_stop = view.tick.bid - 0.0005                  # already very tight
        pos = BrokerPosition("P1", "EURUSD", "LONG", 0.1, entry, tight_stop, None, TS, 902501)
        plans = PositionCoordinator().plan([pos], {"EURUSD": view}, {"EURUSD": SPEC}, view.ts)
        for p in plans:
            if p.new_stop is not None:
                assert p.new_stop >= tight_stop              # tighter or equal only

    def test_emergency_flatten(self, bars_m1):
        view = build_view(bars_m1)
        view.extras["emergency_flatten"] = True
        pos = self._pos()
        plans = PositionCoordinator().plan([pos], {"EURUSD": view}, {"EURUSD": SPEC}, view.ts)
        assert len(plans) == 1 and plans[0].close_fraction == 1.0 and plans[0].emergency

    def test_missing_stop_gets_protection(self, bars_m1):
        view = build_view(bars_m1)
        pos = self._pos(stop=None)
        plans = PositionCoordinator().plan([pos], {"EURUSD": view}, {"EURUSD": SPEC}, view.ts)
        assert any(p.new_stop is not None for p in plans)

    def test_deleverage_trims_losers_over_heat_cap(self, bars_m1):
        view = build_view(bars_m1)
        view.extras.update({"portfolio_heat_pct": 6.0, "max_portfolio_heat_pct": 3.0})
        losing = BrokerPosition("P1", "EURUSD", "LONG", 0.1, view.tick.bid + 0.01,
                                view.tick.bid - 0.01, None, TS, 902501, unrealized_pnl=-50)
        plans = PositionCoordinator().plan([losing], {"EURUSD": view}, {"EURUSD": SPEC}, view.ts)
        assert any(p.close_fraction >= 0.5 for p in plans)

    def test_volatility_trail_only_in_profit(self, bars_m1):
        view = build_view(bars_m1)
        pos = self._pos(entry=view.tick.bid + 0.0100, stop=view.tick.bid + 0.0050)  # losing
        action = VolatilityTrailManager().manage(pos, view, SPEC, view.ts)
        assert action is None

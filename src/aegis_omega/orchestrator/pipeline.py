"""Per-symbol analysis and decision pipeline.

One SymbolPipeline instance owns all state for one instrument: bar
series across timeframes, synthesized custom timeframes, integrity
health, and the analytical agents. ``evaluate()`` runs the complete
chain — integrity → anatomy → sequences → structure → regime → session
→ liquidity → strategy swarm → debate → supervisor → risk — and returns
executed-ready Decisions. The identical pipeline runs live, in paper
mode and inside the event-driven backtester, which eliminates
train/serve skew between research and production.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..broker.base import AccountInfo, BrokerPosition, SymbolSpec
from ..core.clock import Clock
from ..data.aggregation import TimeframeSynthesizer
from ..data.bars import BarSeries
from ..data.integrity import DataIntegrityAgent
from ..debate.consensus import ConsensusEngine
from ..events.calendar import EconomicEventAgent
from ..features.anatomy import CandleAnatomyAgent
from ..features.sequences import detect_sequences
from ..liquidity.quality import LiquidityAgent
from ..messages.schemas import BarMsg, Decision, ExposureReport, TickMsg, TradeProposal
from ..regimes.classifier import RegimeClassifier
from ..risk.authority import RiskAuthority
from ..risk.sizing import volatility_scalar
from ..sessions.intel import SessionIntelligenceAgent
from ..strategies.base import Abstention, MarketView, StrategyAgent
from ..structure.agent import MarketStructureAgent
from ..structure.swings import analyze_structure
from ..supervisor.supreme import SupremeTradeSupervisor


@dataclass
class EvaluationResult:
    symbol: str
    ts: float
    proposals: list[TradeProposal] = field(default_factory=list)
    abstentions: list[Abstention] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    #: (decision, debate_record, risk_verdict) triples for ledger recording
    records: list[tuple] = field(default_factory=list)
    view: MarketView | None = None
    skipped_reason: str = ""


class SymbolPipeline:
    def __init__(
        self,
        symbol: str,
        spec: SymbolSpec,
        timeframes: list[str],
        strategies: list[StrategyAgent],
        consensus: ConsensusEngine,
        supervisor: SupremeTradeSupervisor,
        risk: RiskAuthority,
        integrity: DataIntegrityAgent | None = None,
        liquidity: LiquidityAgent | None = None,
        sessions: SessionIntelligenceAgent | None = None,
        calendar: EconomicEventAgent | None = None,
        clock: Clock | None = None,
        execution_tf: str = "M5",
        context_tf: str = "H1",
        capacity: int = 1200,
        min_bars: int = 60,
    ) -> None:
        self.symbol = symbol
        self.spec = spec
        self.clock = clock or Clock()
        self.timeframes = timeframes
        self.execution_tf = execution_tf if execution_tf in timeframes else timeframes[0]
        self.context_tf = context_tf if context_tf in timeframes else timeframes[-1]
        self.strategies = strategies
        self.consensus = consensus
        self.supervisor = supervisor
        self.risk = risk
        self.integrity = integrity or DataIntegrityAgent(clock=self.clock)
        self.liquidity = liquidity or LiquidityAgent(clock=self.clock)
        self.sessions = sessions or SessionIntelligenceAgent(clock=self.clock)
        self.calendar = calendar
        self.min_bars = min_bars
        self.series: dict[str, BarSeries] = {
            tf: BarSeries(symbol, tf, capacity) for tf in timeframes
        }
        self.synth = TimeframeSynthesizer(symbol, [tf for tf in timeframes if tf != "M1"])
        self.anatomy_agent = CandleAnatomyAgent(clock=self.clock)
        self.structure_agent = MarketStructureAgent(clock=self.clock)
        self.regime_agent = RegimeClassifier(clock=self.clock)
        self.last_tick: TickMsg | None = None
        self.rejected_bars = 0

    # ------------------------------------------------------------------ #
    # Data ingestion                                                      #
    # ------------------------------------------------------------------ #

    def on_tick(self, tick: TickMsg) -> bool:
        verdict = self.integrity.validate_tick(tick, now_utc=self.clock.ts())
        if not verdict.ok:
            return False
        self.last_tick = tick
        self.liquidity.on_tick(tick, self.spec.point)
        return True

    def on_m1_bar(self, bar: BarMsg) -> bool:
        """Feed a completed M1 bar; synthesizes all higher timeframes."""
        verdict = self.integrity.validate_bar(bar)
        if not verdict.ok:
            self.rejected_bars += 1
            return False
        if "M1" in self.series:
            self.series["M1"].append(bar)
        for completed in self.synth.on_m1(bar):
            if completed.timeframe in self.series:
                self.series[completed.timeframe].append(completed)
        return True

    def on_native_bar(self, bar: BarMsg) -> bool:
        """Feed a broker-served bar for a specific timeframe directly."""
        verdict = self.integrity.validate_bar(bar)
        if not verdict.ok:
            self.rejected_bars += 1
            return False
        if bar.timeframe in self.series:
            self.series[bar.timeframe].append(bar)
        return True

    # ------------------------------------------------------------------ #
    # View construction                                                    #
    # ------------------------------------------------------------------ #

    def ready(self) -> bool:
        ex = self.series.get(self.execution_tf)
        return ex is not None and len(ex) >= self.min_bars and self.last_tick is not None

    def build_view(self, ts: float, extras: dict | None = None) -> MarketView | None:
        if not self.ready():
            return None
        arrays: dict[str, dict[str, np.ndarray]] = {}
        anatomy = {}
        seqs = {}
        structure = {}
        regime = {}
        session_report = self.sessions.current(ts)
        session_start = self.sessions.session_start_ts(ts)

        spread_pts = (self.last_tick.ask - self.last_tick.bid) / self.spec.point
        liq = self.liquidity.assess(self.symbol, spread_pts)

        for tf, series in self.series.items():
            if len(series) < self.min_bars:
                continue
            v = series.view()
            arrays[tf] = v
            an = self.anatomy_agent.compute(v["open"], v["high"], v["low"], v["close"], v["tick_volume"])
            anatomy[tf] = an
            seqs[tf] = detect_sequences(v["open"], v["high"], v["low"], v["close"], an)
            structure[tf] = self.structure_agent.report(
                self.symbol, tf, v["time"], v["open"], v["high"], v["low"], v["close"],
                float(an.atr[-1]), self.spec.point, session_start,
            )
            raw_struct = analyze_structure(v["high"], v["low"], v["close"])
            regime[tf] = self.regime_agent.classify(
                self.symbol, tf, an, raw_struct,
                spread_percentile=liq.spread_percentile,
                tick_rate_per_s=(liq.tick_rate_per_s or None)
                if self.liquidity.tick_rate_meaningful else None,
            )

        if self.execution_tf not in arrays:
            return None

        ex_extras = dict(extras or {})
        if session_start is not None:
            ex_arr = arrays[self.execution_tf]
            mask = ex_arr["time"] >= session_start
            if np.any(mask):
                ex_extras.setdefault("session_high", float(np.max(ex_arr["high"][mask])))
                ex_extras.setdefault("session_low", float(np.min(ex_arr["low"][mask])))
                first = np.flatnonzero(mask)[:15]
                ex_extras.setdefault("opening_range_high", float(np.max(ex_arr["high"][first])))
                ex_extras.setdefault("opening_range_low", float(np.min(ex_arr["low"][first])))
                ex_extras.setdefault("session_age_s", ts - session_start)

        return MarketView(
            symbol=self.symbol, execution_tf=self.execution_tf,
            entry_tf=self.execution_tf, context_tf=self.context_tf,
            ts=ts, point=self.spec.point, digits=self.spec.digits,
            tick=self.last_tick, arrays=arrays, anatomy=anatomy,
            sequences=seqs, structure=structure, regime=regime,
            session=session_report, liquidity=liq, extras=ex_extras,
        )

    # ------------------------------------------------------------------ #
    # Full evaluation                                                      #
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        ts: float,
        account: AccountInfo,
        open_positions: list[BrokerPosition],
        open_risk_by_position: dict[str, float],
        exposure: ExposureReport | None = None,
        extras: dict | None = None,
    ) -> EvaluationResult:
        result = EvaluationResult(symbol=self.symbol, ts=ts)
        view = self.build_view(ts, extras)
        if view is None:
            result.skipped_reason = "insufficient data"
            return result
        result.view = view

        news_blocked = False
        if self.calendar is not None:
            status = self.calendar.status(self.symbol, now=ts)
            news_blocked = status.blocked
            if status.seconds_to_next_high_impact is not None:
                view.extras["seconds_to_high_impact_event"] = status.seconds_to_next_high_impact

        # ---- strategy swarm ----
        for strat in self.strategies:
            out = strat.evaluate(view)
            if isinstance(out, Abstention):
                result.abstentions.append(out)
            else:
                result.proposals.append(out)

        if not result.proposals:
            return result

        same_dir_count = {d: sum(1 for p in result.proposals if p.direction == d)
                          for d in {p.direction for p in result.proposals}}

        # ---- debate → supervise → risk ----
        an = view.anatomy[self.execution_tf]
        atr_now = float(an.atr[-1])
        atr_base = float(np.mean(an.atr[-100:])) if an.n >= 100 else atr_now
        vol_scalar = volatility_scalar(atr_now, atr_base)

        for proposal in sorted(result.proposals, key=lambda p: -p.confidence):
            debate = self.consensus.debate(
                proposal, view, exposure=exposure, news_blocked=news_blocked,
                same_direction_proposals=same_dir_count.get(proposal.direction, 1),
            )
            risk_verdict = None
            if debate.consensus.approve:
                entry_ref = proposal.entry_price or (
                    view.tick.ask if proposal.direction.value == "LONG" else view.tick.bid
                )
                risk_verdict = self.risk.authorize(
                    proposal, account, self.spec, open_positions, open_risk_by_position,
                    exposure, entry_ref, ts, volatility_scalar_value=vol_scalar,
                    data_age_s=ts - (self.last_tick.ts_utc if self.last_tick else 0),
                )
            decision = self.supervisor.decide(debate, risk_verdict, ts)
            result.decisions.append(decision)
            result.records.append((decision, debate, risk_verdict))

        return result

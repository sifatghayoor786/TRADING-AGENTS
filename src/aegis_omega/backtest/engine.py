"""Event-driven backtester.

Replays historical M1 bars through the exact production SymbolPipeline
and the SimBrokerAdapter's matching engine — same strategies, same
debate, same supervisor, same risk authority, same execution agent.
Costs (spread, commission, swap, slippage), latency, broker stop rules
and rejections are all simulated. Results carry an explicit dataset
label (IN_SAMPLE / VALIDATION / OUT_OF_SAMPLE / WALK_FORWARD) and are
persisted to the ledger — reported statistics are always computed from
those records, never asserted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..broker.sim_adapter import SimBrokerAdapter, SimConfig, make_spec
from ..core.clock import SimClock
from ..data.bars import TIMEFRAME_SECONDS
from ..database.ledger import Ledger, LedgerReliability
from ..debate.consensus import ConsensusEngine
from ..execution.agent import ExecutionAgent
from ..messages.schemas import Action, BarMsg
from ..orchestrator.pipeline import SymbolPipeline
from ..portfolio.exposure import ExposureAgent
from ..positions.managers import PositionCoordinator
from ..risk.authority import RiskAuthority
from ..risk.limits import RiskLimits
from ..sessions.intel import SessionIntelligenceAgent
from ..strategies.base import StrategyAgent
from ..strategies.registry import build_swarm, entry_strategies
from ..supervisor.supreme import SupremeTradeSupervisor


@dataclass
class BacktestConfig:
    symbol: str = "EURUSD"
    timeframes: tuple[str, ...] = ("M1", "M5", "M15", "H1")
    execution_tf: str = "M5"
    context_tf: str = "H1"
    initial_balance: float = 10_000.0
    label: str = "IN_SAMPLE"
    run_label: str = "backtest"
    evaluation_stride_bars: int = 1        # evaluate every N completed M1 bars
    min_confidence: float = 0.55
    max_uncertainty: float = 0.45
    strategies: list[str] | None = None
    limits: RiskLimits | None = None
    sim: SimConfig | None = None
    warmup_bars: int = 400


@dataclass
class BacktestResult:
    label: str
    run_label: str
    symbol: str
    bars_processed: int = 0
    proposals: int = 0
    approved_decisions: int = 0
    rejected_decisions: int = 0
    orders_submitted: int = 0
    orders_accepted: int = 0
    trades_closed: int = 0
    final_balance: float = 0.0
    final_equity: float = 0.0
    ledger: Ledger | None = None
    rejection_reasons: dict[str, int] = field(default_factory=dict)


class BacktestEngine:
    def __init__(self, config: BacktestConfig, ledger: Ledger | None = None) -> None:
        self.config = config
        self.ledger = ledger or Ledger(":memory:")
        self.clock = SimClock()
        sim_cfg = config.sim or SimConfig(initial_balance=config.initial_balance)
        self.broker = SimBrokerAdapter(sim_cfg)
        if self.broker.symbol_spec(config.symbol) is None:
            self.broker.add_symbol(make_spec(config.symbol))
        self.broker.connect()
        spec = self.broker.symbol_spec(config.symbol)

        swarm = build_swarm(config.strategies, clock=self.clock)
        self.strategies: list[StrategyAgent] = entry_strategies(swarm)
        limits = config.limits or RiskLimits()
        self.risk = RiskAuthority(limits, clock=self.clock)
        self.exposure = ExposureAgent(clock=self.clock)
        self.execution = ExecutionAgent(self.broker, self.ledger, clock=self.clock)
        self.coordinator = PositionCoordinator(clock=self.clock)
        from ..liquidity.quality import LiquidityAgent
        self.pipeline = SymbolPipeline(
            symbol=config.symbol, spec=spec,
            timeframes=list(config.timeframes),
            strategies=self.strategies,
            consensus=ConsensusEngine(reliability=LedgerReliability(self.ledger), clock=self.clock),
            supervisor=SupremeTradeSupervisor(config.min_confidence, config.max_uncertainty,
                                              clock=self.clock),
            risk=self.risk,
            liquidity=LiquidityAgent(tick_rate_meaningful=False, clock=self.clock),
            sessions=SessionIntelligenceAgent(clock=self.clock),
            clock=self.clock,
            execution_tf=config.execution_tf,
            context_tf=config.context_tf,
        )
        self._risk_by_position: dict[str, float] = {}
        self._recorded_trades: set[tuple[str, float]] = set()

    # ------------------------------------------------------------------ #

    def run(self, bars_m1: list[BarMsg]) -> BacktestResult:
        cfg = self.config
        result = BacktestResult(label=cfg.label, run_label=cfg.run_label,
                                symbol=cfg.symbol, ledger=self.ledger)
        stride = max(cfg.evaluation_stride_bars, 1)
        m1_seconds = TIMEFRAME_SECONDS["M1"]

        for i, bar in enumerate(bars_m1):
            bar_close_ts = bar.ts_open + m1_seconds
            self.clock.set(float(bar_close_ts))
            # Feed the simulated broker first (fills stops/targets intrabar),
            # then the pipeline (which only ever sees completed bars).
            self.broker.process_bar(bar)
            tick = self.broker.tick(cfg.symbol)
            if tick is not None:
                self.pipeline.on_tick(tick)
            self.pipeline.on_m1_bar(bar)
            self.exposure.on_close_price(cfg.symbol, bar.close)
            result.bars_processed += 1

            self._collect_closed_trades(result)

            if i < cfg.warmup_bars or i % stride != 0:
                continue
            if not self.pipeline.ready():
                continue

            account = self.broker.account()
            positions = self.broker.positions()
            self._risk_by_position = {p.position_id: self._risk_by_position.get(p.position_id, 0.0)
                                      for p in positions}
            exposure_report = self.exposure.report(positions, self._risk_by_position, account.equity)

            self.risk.evaluate_breakers(account, data_age_s=0.0, ts=self.clock.ts())

            evaluation = self.pipeline.evaluate(
                self.clock.ts(), account, positions, self._risk_by_position, exposure_report,
            )
            result.proposals += len(evaluation.proposals)

            for decision, debate, risk_verdict in evaluation.records:
                self.ledger.record_debate(self.clock.ts(), debate)
                if risk_verdict is not None:
                    self.ledger.record_risk_check(self.clock.ts(), risk_verdict)
                self.ledger.record_decision(self.clock.ts(), decision)
                if decision.action == Action.REJECT:
                    result.rejected_decisions += 1
                    key = decision.rejection_reason.split(":")[0][:60] or "unspecified"
                    result.rejection_reasons[key] = result.rejection_reasons.get(key, 0) + 1
                    continue
                result.approved_decisions += 1
                atr = evaluation.view.atr() if evaluation.view else 0.0
                res = self.execution.execute(decision, self.clock.ts(), atr=atr,
                                             signal_price=evaluation.view.tick.mid if evaluation.view else None)
                result.orders_submitted += 1
                self.risk.on_order_submitted(self.clock.ts())
                if res.accepted:
                    result.orders_accepted += 1
                    self.risk.on_slippage(res.slippage_points, self.clock.ts())
                    if res.position_id and risk_verdict is not None:
                        self._risk_by_position[res.position_id] = risk_verdict.risk_amount
                else:
                    self.risk.on_execution_error(self.clock.ts())

            # ---- position management pass ----
            self._manage_positions(evaluation)

        # Final mark and collection
        self._collect_closed_trades(result)
        account = self.broker.account()
        result.final_balance = account.balance
        result.final_equity = account.equity
        result.trades_closed = len(self.ledger.trades(run_label=cfg.run_label))
        return result

    # ------------------------------------------------------------------ #

    def _manage_positions(self, evaluation) -> None:
        if evaluation.view is None:
            return
        positions = [p for p in self.broker.positions() if p.symbol == self.config.symbol]
        if not positions:
            return
        view_map = {self.config.symbol: evaluation.view}
        spec_map = {self.config.symbol: self.pipeline.spec}
        evaluation.view.extras.setdefault("emergency_flatten", self.risk.emergency_flatten_requested)
        for action in self.coordinator.plan(positions, view_map, spec_map, self.clock.ts()):
            if action.close_fraction >= 1.0:
                self.broker.close_position(action.position_id)
            elif action.close_fraction > 0:
                pos = next((p for p in positions if p.position_id == action.position_id), None)
                if pos is not None:
                    self.broker.close_position(action.position_id, volume=pos.volume * action.close_fraction)
            if action.new_stop is not None:
                self.broker.modify_position(action.position_id, action.new_stop, action.new_target)

    def _collect_closed_trades(self, result: BacktestResult) -> None:
        for t in self.broker.closed_trades_since(0.0):
            key = (t.position_id, t.close_ts)
            if key in self._recorded_trades:
                continue
            self._recorded_trades.add(key)
            self.ledger.record_trade(t, mode="BACKTEST", run_label=self.config.run_label,
                                     timeframe=self.config.execution_tf)
            net = t.gross_pnl - t.commission + t.swap
            self.risk.on_trade_closed(net, self.clock.ts())

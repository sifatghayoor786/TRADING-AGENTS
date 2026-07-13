"""Chief Orchestrator Agent.

Supervises the whole system: starts/stops per-symbol workers as asyncio
tasks, maintains heartbeats, routes market data, detects failed agents,
restarts recoverable components, enforces readiness before trading and
drives SAFE/HALT transitions. Deterministic ordering is preserved per
symbol (each symbol's events are processed by exactly one worker in
arrival order).
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from typing import Any

from ..broker.base import BrokerAdapter
from ..core.agent import AgentBase
from ..core.clock import Clock
from ..core.logging import get_logger
from ..core.modes import AgentHealth, Mode, SystemState
from ..database.ledger import Ledger
from ..execution.agent import ExecutionAgent
from ..messages.schemas import Action
from ..portfolio.exposure import ExposureAgent
from ..positions.managers import PositionCoordinator
from ..risk.authority import RiskAuthority
from .pipeline import SymbolPipeline

log = get_logger(__name__)


@dataclass
class WorkerStats:
    symbol: str
    evaluations: int = 0
    proposals: int = 0
    decisions: int = 0
    executed: int = 0
    last_run_ts: float = 0.0
    restarts: int = 0


@dataclass
class OrchestratorStatus:
    state: SystemState
    mode: Mode
    workers: dict[str, WorkerStats] = field(default_factory=dict)
    agents: list[dict[str, Any]] = field(default_factory=list)
    breaker: str | None = None
    candidate_signals: int = 0
    approved_signals: int = 0
    rejected_signals: int = 0


class ChiefOrchestrator(AgentBase):
    kind = "orchestrator"
    name = "chief"
    version = "1.2.0"
    purpose = "System supervision: workers, heartbeats, readiness gating, SAFE/HALT transitions."

    def __init__(
        self,
        mode: Mode,
        adapter: BrokerAdapter,
        pipelines: dict[str, SymbolPipeline],
        risk: RiskAuthority,
        execution: ExecutionAgent,
        exposure: ExposureAgent,
        ledger: Ledger,
        evaluation_interval_s: float = 2.0,
        heartbeat_timeout_s: float = 60.0,
        max_worker_restarts: int = 5,
        synthetic_demo_feed: bool = False,
        clock: Clock | None = None,
        **kw,
    ) -> None:
        super().__init__(clock=clock, **kw)
        #: When the broker is the simulator there is no market feed; this
        #: flag enables a clearly-labeled deterministic synthetic feed so
        #: PAPER mode is demonstrable end-to-end. Never data for research.
        self.synthetic_demo_feed = synthetic_demo_feed
        self.mode = mode
        self.adapter = adapter
        self.pipelines = pipelines
        self.risk = risk
        self.execution = execution
        self.exposure = exposure
        self.ledger = ledger
        self.evaluation_interval_s = evaluation_interval_s
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.max_worker_restarts = max_worker_restarts
        self.state = SystemState.BOOTING
        self.coordinator = PositionCoordinator(clock=self.clock)
        self._tasks: dict[str, asyncio.Task] = {}
        self._stats: dict[str, WorkerStats] = {s: WorkerStats(s) for s in pipelines}
        self._risk_by_position: dict[str, float] = {}
        self._registered_agents: list[AgentBase] = []
        self._demo_last: dict[str, tuple[float, int]] = {}
        self._stop = asyncio.Event()
        self.totals = {"candidates": 0, "approved": 0, "rejected": 0}

    def register_agents(self, agents: list[AgentBase]) -> None:
        self._registered_agents.extend(agents)

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    async def start(self) -> None:
        status = self.adapter.status()
        if not status.connected:
            status = self.adapter.connect()
        if not status.connected:
            self.state = SystemState.SAFE
            self.ledger.record_event("startup_failed", self.agent_id,
                                     {"detail": status.detail}, self.clock.ts())
            return
        # Readiness gate: reconcile before any trading.
        self.execution.reconcile(self.clock.ts())
        self.state = SystemState.READY
        self._stop.clear()
        for agent in self._registered_agents:
            if agent.health == AgentHealth.STARTING:
                agent.start()
        if self.synthetic_demo_feed:
            self._bootstrap_synthetic_history()
            self._tasks["_feed"] = asyncio.create_task(self._synthetic_feed())
        for symbol in self.pipelines:
            self._tasks[symbol] = asyncio.create_task(self._worker(symbol))
        self._tasks["_monitor"] = asyncio.create_task(self._monitor())
        self.state = SystemState.RUNNING
        self.ledger.record_event("started", self.agent_id, {"mode": self.mode.value},
                                 self.clock.ts())
        self.start_heartbeat()

    def start_heartbeat(self) -> None:
        super().start()

    async def stop(self) -> None:
        self._stop.set()
        for task in self._tasks.values():
            task.cancel()
        for task in self._tasks.values():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tasks.clear()
        self.state = SystemState.HALTED
        self.ledger.record_event("stopped", self.agent_id, {}, self.clock.ts())

    def pause(self) -> None:
        if self.state == SystemState.RUNNING:
            self.state = SystemState.PAUSED

    def resume(self) -> None:
        if self.state in (SystemState.PAUSED, SystemState.SAFE) and not self.risk.breaker.tripped:
            self.state = SystemState.RUNNING

    def enter_safe_mode(self, reason: str) -> None:
        self.state = SystemState.SAFE
        self.ledger.record_event("safe_mode", self.agent_id, {"reason": reason}, self.clock.ts())

    async def halt(self, close_all: bool = False) -> None:
        if close_all:
            self.execution.emergency_close_all(self.clock.ts())
        await self.stop()

    def close_all(self) -> None:
        self.execution.emergency_close_all(self.clock.ts())

    # ------------------------------------------------------------------ #
    # Workers                                                             #
    # ------------------------------------------------------------------ #

    async def _worker(self, symbol: str) -> None:
        pipeline = self.pipelines[symbol]
        stats = self._stats[symbol]
        while not self._stop.is_set():
            try:
                await asyncio.sleep(self.evaluation_interval_s)
                if self.state != SystemState.RUNNING:
                    continue
                tick = self.adapter.tick(symbol)
                if tick is not None:
                    pipeline.on_tick(tick)
                    self.exposure.on_close_price(symbol, tick.mid)
                for bar in self.adapter.bars(symbol, "M1", 3):
                    if bar.complete:
                        try:
                            pipeline.on_m1_bar(bar)
                        except ValueError:
                            pass          # out-of-order duplicates from polling are dropped
                if not pipeline.ready():
                    continue

                account = self.adapter.account()
                positions = self.adapter.positions()
                self._risk_by_position = {
                    p.position_id: self._risk_by_position.get(p.position_id, 0.0) for p in positions
                }
                exposure_report = self.exposure.report(positions, self._risk_by_position, account.equity)
                data_age = self.clock.ts() - (tick.ts_utc if tick else 0)
                self.risk.evaluate_breakers(account, data_age_s=max(data_age, 0.0), ts=self.clock.ts())
                if self.risk.breaker.tripped and self.state == SystemState.RUNNING:
                    self.enter_safe_mode(f"breaker: {self.risk.breaker.name}")

                evaluation = pipeline.evaluate(
                    self.clock.ts(), account, positions, self._risk_by_position, exposure_report,
                )
                stats.evaluations += 1
                stats.proposals += len(evaluation.proposals)
                stats.last_run_ts = self.clock.ts()
                self.totals["candidates"] += len(evaluation.proposals)

                for decision, debate, risk_verdict in evaluation.records:
                    self.ledger.record_debate(self.clock.ts(), debate)
                    if risk_verdict is not None:
                        self.ledger.record_risk_check(self.clock.ts(), risk_verdict)
                    self.ledger.record_decision(self.clock.ts(), decision)
                    stats.decisions += 1
                    if decision.action == Action.REJECT:
                        self.totals["rejected"] += 1
                        continue
                    self.totals["approved"] += 1
                    if self.mode.evaluates_signals and self.mode != Mode.SHADOW:
                        atr = evaluation.view.atr() if evaluation.view else 0.0
                        res = self.execution.execute(
                            decision, self.clock.ts(), atr=atr,
                            signal_price=evaluation.view.tick.mid if evaluation.view else None,
                        )
                        self.risk.on_order_submitted(self.clock.ts())
                        if res.accepted:
                            stats.executed += 1
                            self.risk.on_slippage(res.slippage_points, self.clock.ts())
                            if res.position_id and risk_verdict is not None:
                                self._risk_by_position[res.position_id] = risk_verdict.risk_amount
                        else:
                            self.risk.on_execution_error(self.clock.ts())

                self._manage_positions(symbol, evaluation, positions)
                self.heartbeat()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                stats.restarts += 1
                self.ledger.record_event("worker_error", self.agent_id,
                                         {"symbol": symbol, "error": str(exc)}, self.clock.ts())
                log.exception("worker %s error", symbol)
                if stats.restarts > self.max_worker_restarts:
                    self.enter_safe_mode(f"worker {symbol} failed {stats.restarts} times")
                    return

    def _manage_positions(self, symbol: str, evaluation, positions) -> None:
        if evaluation.view is None:
            return
        mine = [p for p in positions if p.symbol == symbol]
        if not mine:
            return
        evaluation.view.extras["emergency_flatten"] = self.risk.emergency_flatten_requested
        plans = self.coordinator.plan(mine, {symbol: evaluation.view},
                                      {symbol: self.pipelines[symbol].spec}, self.clock.ts())
        for action in plans:
            if action.close_fraction >= 1.0:
                self.adapter.close_position(action.position_id)
            elif action.close_fraction > 0:
                pos = next((p for p in mine if p.position_id == action.position_id), None)
                if pos is not None:
                    self.adapter.close_position(action.position_id, volume=pos.volume * action.close_fraction)
            if action.new_stop is not None:
                self.adapter.modify_position(action.position_id, action.new_stop, action.new_target)
            self.ledger.record_event("position_management", self.agent_id, {
                "position_id": action.position_id, "manager": action.manager,
                "close_fraction": action.close_fraction, "new_stop": action.new_stop,
                "reasons": action.reasons,
            }, self.clock.ts())

    # ------------------------------------------------------------------ #
    # Synthetic demo feed (simulator-only, clearly labeled)               #
    # ------------------------------------------------------------------ #

    def _demo_start_price(self, symbol: str) -> float:
        spec = self.pipelines[symbol].spec
        if symbol.startswith("XAU"):
            return 2000.0
        if symbol.startswith("XAG"):
            return 24.0
        return 150.0 if spec.digits == 3 else 1.1000

    def _bootstrap_synthetic_history(self) -> None:
        """Warm every pipeline with deterministic SYNTHETIC history ending
        now, so the dashboard is alive immediately after start."""
        from ..data.synthetic import synthetic_m1
        now = int(self.clock.ts())
        for i, (symbol, pipeline) in enumerate(self.pipelines.items()):
            price = self._demo_start_price(symbol)
            bars = synthetic_m1(symbol=symbol, n=600, seed=1000 + i,
                                start_ts=now - 600 * 60, start_price=price,
                                base_vol=price * 7e-5)
            for bar in bars:
                if hasattr(self.adapter, "process_bar"):
                    self.adapter.process_bar(bar)
                pipeline.on_m1_bar(bar)
            self._demo_last[symbol] = (bars[-1].close, bars[-1].ts_open)
        self.ledger.record_event("synthetic_demo_feed", self.agent_id,
                                 {"note": "SYNTHETIC demonstration feed active — "
                                          "not market data, not research evidence"},
                                 self.clock.ts())
        log.warning("SYNTHETIC demo feed active (simulated broker, no market data source)")

    async def _synthetic_feed(self) -> None:
        """Real-time-paced continuation of the synthetic series: a tick per
        second, a completed M1 bar each minute. Timestamps track the wall
        clock so staleness/clock-drift checks behave exactly as live."""
        import random

        from ..messages.schemas import BarMsg, TickMsg
        rng = random.Random(2024)
        forming: dict[str, list[float]] = {}
        while not self._stop.is_set():
            await asyncio.sleep(1.0)
            now = self.clock.ts()
            for symbol, pipeline in self.pipelines.items():
                price, last_bar_ts = self._demo_last[symbol]
                vol = price * 2e-5
                price = max(price + rng.gauss(0, vol), price * 0.5)
                spec = pipeline.spec
                half = spec.spread_typical_points * spec.point / 2
                if hasattr(self.adapter, "set_tick"):
                    self.adapter.set_tick(TickMsg(symbol=symbol, ts_utc=now,
                                                  bid=price - half, ask=price + half))
                path = forming.setdefault(symbol, [price])
                path.append(price)
                bar_open = last_bar_ts + 60
                if now >= bar_open + 60:          # bucket complete
                    o, h, l, c = path[0], max(path), min(path), path[-1]
                    bar = BarMsg(symbol=symbol, timeframe="M1", ts_open=bar_open,
                                 open=round(o, spec.digits), high=round(h, spec.digits),
                                 low=round(l, spec.digits), close=round(c, spec.digits),
                                 tick_volume=float(len(path)),
                                 spread_points=spec.spread_typical_points)
                    if hasattr(self.adapter, "process_bar"):
                        self.adapter.process_bar(bar)
                    forming[symbol] = [price]
                    self._demo_last[symbol] = (price, bar_open)
                else:
                    self._demo_last[symbol] = (price, last_bar_ts)

    # ------------------------------------------------------------------ #
    # Monitoring                                                          #
    # ------------------------------------------------------------------ #

    async def _monitor(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(max(self.evaluation_interval_s * 5, 5.0))
            for agent in self._registered_agents:
                if agent.health == AgentHealth.FAILED:
                    self.enter_safe_mode(f"agent {agent.agent_id} FAILED")
            # record a positions snapshot for recovery/forensics
            try:
                positions = self.adapter.positions()
                self.ledger.record_position_snapshot(
                    self.clock.ts(),
                    [{"id": p.position_id, "symbol": p.symbol, "dir": p.direction,
                      "vol": p.volume, "entry": p.entry_price, "sl": p.stop_price} for p in positions],
                )
            except Exception:
                pass

    def status(self) -> OrchestratorStatus:
        return OrchestratorStatus(
            state=self.state, mode=self.mode, workers=dict(self._stats),
            agents=[a.describe() for a in self._registered_agents],
            breaker=self.risk.breaker.name if self.risk.breaker.tripped else None,
            candidate_signals=self.totals["candidates"],
            approved_signals=self.totals["approved"],
            rejected_signals=self.totals["rejected"],
        )

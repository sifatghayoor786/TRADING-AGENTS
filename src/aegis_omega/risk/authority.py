"""Independent Risk Authority.

Holds unconditional veto power over every trade. Enforces per-trade,
portfolio, currency, correlation, rate, loss and margin limits; trips
circuit breakers (consecutive losses, abnormal slippage, execution
errors, stale data, news); manages strategy/symbol quarantine; and can
order emergency flattening. No martingale and no loss-based escalation
exist anywhere in sizing — sizes only shrink under stress.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from ..broker.base import AccountInfo, BrokerPosition, SymbolSpec
from ..broker.symbols import split_currencies
from ..core.agent import AgentBase
from ..messages.schemas import AgentEnvelope, ExposureReport, RiskVerdict, TradeProposal
from .limits import RiskLimits
from .sizing import SizingResult, stop_based_size


@dataclass
class BreakerState:
    tripped: bool = False
    name: str = ""
    reason: str = ""
    tripped_ts: float = 0.0


@dataclass
class RiskCounters:
    day_key: str = ""
    week_key: str = ""
    trades_today: int = 0
    realized_pnl_today: float = 0.0
    realized_pnl_week: float = 0.0
    consecutive_losses: int = 0
    abnormal_slippage_events: deque = field(default_factory=lambda: deque(maxlen=50))
    execution_errors: deque = field(default_factory=lambda: deque(maxlen=50))
    order_times: deque = field(default_factory=lambda: deque(maxlen=200))
    equity_peak: float = 0.0


class RiskAuthority(AgentBase):
    kind = "risk"
    name = "authority"
    version = "1.3.0"
    purpose = "Unconditional veto power: limits, breakers, quarantine and emergency flattening."

    def __init__(self, limits: RiskLimits, **kw) -> None:
        super().__init__(**kw)
        self.limits = limits
        self.counters = RiskCounters()
        self.breaker = BreakerState()
        self.quarantined_strategies: set[str] = set()
        self.quarantined_symbols: set[str] = set()
        self.emergency_flatten_requested = False

    # ------------------------------------------------------------------ #
    # Outcome / telemetry feeds                                           #
    # ------------------------------------------------------------------ #

    def on_trade_closed(self, net_pnl: float, ts: float) -> None:
        self._roll_periods(ts)
        self.counters.realized_pnl_today += net_pnl
        self.counters.realized_pnl_week += net_pnl
        if net_pnl < 0:
            self.counters.consecutive_losses += 1
        else:
            self.counters.consecutive_losses = 0

    def on_order_submitted(self, ts: float) -> None:
        self._roll_periods(ts)
        self.counters.trades_today += 1
        self.counters.order_times.append(ts)

    def on_slippage(self, slippage_points: float, ts: float) -> None:
        if slippage_points >= self.limits.abnormal_slippage_points:
            self.counters.abnormal_slippage_events.append(ts)

    def on_execution_error(self, ts: float) -> None:
        self.counters.execution_errors.append(ts)

    def quarantine_strategy(self, strategy_id: str, reason: str = "") -> None:
        self.quarantined_strategies.add(strategy_id)

    def quarantine_symbol(self, symbol: str, reason: str = "") -> None:
        self.quarantined_symbols.add(symbol)

    def request_emergency_flatten(self, reason: str) -> None:
        self.emergency_flatten_requested = True
        self._trip("emergency_flatten", reason, self.clock.ts())

    def _roll_periods(self, ts: float) -> None:
        import datetime as dt
        d = dt.datetime.fromtimestamp(ts, dt.UTC)
        day_key = d.strftime("%Y-%m-%d")
        week_key = f"{d.isocalendar().year}-W{d.isocalendar().week}"
        if day_key != self.counters.day_key:
            self.counters.day_key = day_key
            self.counters.trades_today = 0
            self.counters.realized_pnl_today = 0.0
        if week_key != self.counters.week_key:
            self.counters.week_key = week_key
            self.counters.realized_pnl_week = 0.0

    def _trip(self, name: str, reason: str, ts: float) -> None:
        self.breaker = BreakerState(True, name, reason, ts)

    def reset_breaker(self) -> None:
        self.breaker = BreakerState()
        self.emergency_flatten_requested = False

    # ------------------------------------------------------------------ #
    # Breaker evaluation                                                  #
    # ------------------------------------------------------------------ #

    def evaluate_breakers(self, account: AccountInfo, data_age_s: float, ts: float,
                          news_breaker_active: bool = False) -> BreakerState:
        self._roll_periods(ts)
        c = self.counters
        L = self.limits
        c.equity_peak = max(c.equity_peak, account.equity)

        if account.balance > 0:
            if c.realized_pnl_today <= -account.balance * L.max_daily_loss_pct / 100.0:
                self._trip("daily_loss", f"daily loss {c.realized_pnl_today:.2f}", ts)
            elif c.realized_pnl_week <= -account.balance * L.max_weekly_loss_pct / 100.0:
                self._trip("weekly_loss", f"weekly loss {c.realized_pnl_week:.2f}", ts)
        if c.equity_peak > 0:
            dd = (c.equity_peak - account.equity) / c.equity_peak * 100.0
            if dd >= L.max_drawdown_pct:
                self._trip("max_drawdown", f"drawdown {dd:.2f}%", ts)
        if c.consecutive_losses >= L.consecutive_loss_breaker:
            self._trip("consecutive_losses", f"{c.consecutive_losses} consecutive losses", ts)
        recent_slip = [t for t in c.abnormal_slippage_events if ts - t < 3600]
        if len(recent_slip) >= L.abnormal_slippage_count:
            self._trip("abnormal_slippage", f"{len(recent_slip)} abnormal slippage events/h", ts)
        recent_err = [t for t in c.execution_errors if ts - t < 3600]
        if len(recent_err) >= L.execution_error_breaker:
            self._trip("execution_errors", f"{len(recent_err)} execution errors/h", ts)
        if data_age_s > L.stale_data_seconds:
            self._trip("stale_data", f"market data {data_age_s:.0f}s old", ts)
        if news_breaker_active:
            self._trip("news_event", "high-impact event window", ts)
        return self.breaker

    # ------------------------------------------------------------------ #
    # Trade authorization                                                 #
    # ------------------------------------------------------------------ #

    def authorize(
        self,
        proposal: TradeProposal,
        account: AccountInfo,
        spec: SymbolSpec,
        open_positions: list[BrokerPosition],
        open_risk_by_position: dict[str, float],
        exposure: ExposureReport | None,
        entry_price: float,
        ts: float,
        volatility_scalar_value: float = 1.0,
        data_age_s: float = 0.0,
    ) -> RiskVerdict:
        t0 = time.monotonic()
        self._roll_periods(ts)
        L = self.limits
        checks: dict[str, bool] = {}
        vetoes: list[str] = []

        def check(name: str, ok: bool, veto_msg: str = "") -> None:
            checks[name] = ok
            if not ok:
                vetoes.append(veto_msg or name)

        check("breaker_clear", not self.breaker.tripped,
              f"breaker tripped: {self.breaker.name} — {self.breaker.reason}" if self.breaker.tripped else "")
        check("strategy_not_quarantined", proposal.strategy_id not in self.quarantined_strategies,
              f"strategy {proposal.strategy_id} quarantined")
        check("symbol_not_quarantined", proposal.symbol not in self.quarantined_symbols,
              f"symbol {proposal.symbol} quarantined")
        check("data_fresh", data_age_s <= L.stale_data_seconds,
              f"stale data {data_age_s:.0f}s")

        # ---- position count limits ----
        check("max_open_positions", len(open_positions) < L.max_open_positions,
              f"open positions {len(open_positions)} at limit {L.max_open_positions}")
        same_symbol = [p for p in open_positions if p.symbol == proposal.symbol]
        check("max_positions_per_symbol", len(same_symbol) < L.max_positions_per_symbol,
              f"{proposal.symbol} already has {len(same_symbol)} position(s)")

        # ---- rate limits ----
        recent_orders = [t for t in self.counters.order_times if ts - t < 60]
        check("order_rate", len(recent_orders) < L.max_orders_per_minute,
              f"{len(recent_orders)} orders in last minute")
        check("daily_trade_cap", self.counters.trades_today < L.max_daily_trades,
              f"daily trade cap {L.max_daily_trades} reached")

        # ---- sizing ----
        risk_pct = L.risk_per_trade_pct
        for cap_map, key in ((L.instrument_risk_caps_pct, proposal.symbol),
                             (L.strategy_risk_caps_pct, proposal.strategy_id),
                             (L.session_risk_caps_pct, proposal.session_context.value)):
            if key in cap_map:
                risk_pct = min(risk_pct, cap_map[key])

        sizing: SizingResult = stop_based_size(
            equity=account.equity, risk_pct=risk_pct,
            entry=entry_price, stop=proposal.stop_price, spec=spec,
            volatility_scalar=volatility_scalar_value,
        )
        check("sizing_valid", sizing.volume > 0, f"sizing failed: {sizing.reason}")

        # ---- open risk & heat ----
        open_risk = sum(open_risk_by_position.values())
        open_risk_pct = open_risk / account.equity * 100.0 if account.equity > 0 else 100.0
        new_total = open_risk_pct + sizing.risk_pct
        check("max_open_risk", new_total <= L.max_open_risk_pct,
              f"open risk would reach {new_total:.2f}% > {L.max_open_risk_pct}%")
        check("portfolio_heat", new_total <= L.max_portfolio_heat_pct * 1.5,
              f"portfolio heat {new_total:.2f}% beyond envelope")

        # ---- currency & correlation exposure ----
        if exposure is not None and account.equity > 0:
            base, quote = split_currencies(proposal.symbol)
            sign = 1.0 if proposal.direction.value == "LONG" else -1.0
            for ccy, delta in ((base, sign), (quote, -sign)):
                if not ccy:
                    continue
                current = exposure.currency_exposure.get(ccy, 0.0)
                projected = abs(current + delta * sizing.risk_pct)
                if projected > L.max_currency_exposure_pct:
                    check(f"currency_exposure_{ccy}", False,
                          f"{ccy} exposure would reach {projected:.2f}% > {L.max_currency_exposure_pct}%")
                    break
            for cluster in exposure.correlated_clusters:
                if proposal.symbol in cluster:
                    cluster_risk = sum(
                        open_risk_by_position.get(p.position_id, 0.0)
                        for p in open_positions if p.symbol in cluster
                    ) / account.equity * 100.0
                    if cluster_risk + sizing.risk_pct > L.max_correlated_exposure_pct:
                        check("correlated_exposure", False,
                              f"correlated cluster risk would reach {cluster_risk + sizing.risk_pct:.2f}%")
                    break

        # ---- margin ----
        from ..broker.base import MarginModel
        margin_needed = MarginModel(leverage=account.leverage or 100).required_margin(
            spec, sizing.volume, entry_price
        )
        if account.equity > 0:
            projected_margin = account.margin + margin_needed
            utilization = projected_margin / account.equity * 100.0
            check("margin_utilization", utilization <= L.max_margin_utilization_pct,
                  f"margin utilization would reach {utilization:.1f}% > {L.max_margin_utilization_pct}%")
            if projected_margin > 0:
                projected_level = account.equity / projected_margin * 100.0
                check("margin_level", projected_level >= L.min_margin_level_pct,
                      f"margin level would fall to {projected_level:.0f}% < {L.min_margin_level_pct}%")
        check("free_margin", margin_needed <= account.margin_free,
              f"margin {margin_needed:.2f} exceeds free {account.margin_free:.2f}")

        approved = all(checks.values())
        latency = self.observe_latency(t0)
        self.mark_success()
        return RiskVerdict(
            envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                   ts_utc=ts, latency_ms=latency),
            proposal_id=proposal.proposal_id,
            approved=approved,
            volume=sizing.volume if approved else 0.0,
            risk_amount=sizing.risk_amount if approved else 0.0,
            risk_pct=sizing.risk_pct if approved else 0.0,
            checks=checks,
            veto_reasons=vetoes,
            breaker_tripped=self.breaker.name if self.breaker.tripped else None,
        )

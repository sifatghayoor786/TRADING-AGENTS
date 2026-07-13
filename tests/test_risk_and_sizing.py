"""Risk authority vetoes, lot sizing, margin caps, exposure caps, loss
breakers and quarantine — the safety core."""

from __future__ import annotations

import pytest

from aegis_omega.broker.base import AccountInfo, BrokerPosition
from aegis_omega.broker.sim_adapter import make_spec
from aegis_omega.core.ids import new_uuid
from aegis_omega.messages.schemas import (
    Action,
    AgentEnvelope,
    Direction,
    ExposureReport,
    RegimeLabel,
    SessionName,
    TradeProposal,
)
from aegis_omega.risk.authority import RiskAuthority
from aegis_omega.risk.limits import RiskLimits
from aegis_omega.risk.sizing import stop_based_size, volatility_scalar

SPEC = make_spec("EURUSD")
TS = 1_700_000_000.0


def account(balance=10_000.0, equity=None, margin=0.0, margin_free=None, leverage=100):
    equity = equity if equity is not None else balance
    return AccountInfo(login="t", server="s", broker="b", currency="USD",
                       balance=balance, equity=equity, margin=margin,
                       margin_free=margin_free if margin_free is not None else equity - margin,
                       margin_level=(equity / margin * 100) if margin else 0.0,
                       leverage=leverage, is_demo=True, trade_allowed=True)


def proposal(symbol="EURUSD", entry=1.1000, stop=1.0950, strategy="strategy.test",
             direction=Direction.LONG):
    return TradeProposal(
        envelope=AgentEnvelope(agent_id=strategy, ts_utc=TS),
        proposal_id=new_uuid(), strategy_id=strategy, symbol=symbol, timeframe="M5",
        direction=direction, order_action=Action.OPEN_LONG if direction == Direction.LONG else Action.OPEN_SHORT,
        stop_price=stop, target_price=entry + 2 * (entry - stop) if direction == Direction.LONG else None,
        signal_bar_time=int(TS) - 60, confidence=0.7, uncertainty=0.2,
        regime_context=RegimeLabel.STRONG_TREND, session_context=SessionName.LONDON,
    )


class TestSizing:
    def test_stop_based_size_exact(self):
        # equity 10k, risk 0.5% = $50 budget; stop 1.1000->1.0950 = 500 points
        # (5-digit); EURUSD is $1/point/lot -> 50 / 500 = 0.10 lots.
        r = stop_based_size(10_000, 0.5, 1.1000, 1.0950, SPEC)
        assert r.volume == pytest.approx(0.10, abs=0.011)
        assert r.risk_amount <= 50 * 1.01
        assert r.risk_pct <= 0.51

    def test_size_never_rounds_up(self):
        r = stop_based_size(10_000, 0.5, 1.1000, 1.0950, SPEC)
        value_per_point = SPEC.tick_value * (SPEC.point / SPEC.tick_size)
        assert r.volume * r.stop_points * value_per_point <= 50 + 1e-6

    def test_zero_stop_distance_refused(self):
        r = stop_based_size(10_000, 0.5, 1.1, 1.1, SPEC)
        assert r.volume == 0.0

    def test_below_minimum_lot_refused(self):
        r = stop_based_size(50, 0.1, 1.1000, 1.0900, SPEC)   # $0.05 risk budget
        assert r.volume == 0.0 and "minimum lot" in r.reason

    def test_volatility_scalar_only_shrinks(self):
        assert volatility_scalar(1.0, 1.0) == 1.0
        assert volatility_scalar(0.5, 1.0) == 1.0            # calm never amplifies
        assert volatility_scalar(2.0, 1.0) == pytest.approx(0.5)
        assert volatility_scalar(10.0, 1.0) >= 1 / 3          # bounded shrink

    def test_no_martingale_possible(self):
        """Sizing is a pure function of equity/stop — identical inputs give
        identical volume regardless of any loss history."""
        r1 = stop_based_size(10_000, 0.5, 1.1000, 1.0950, SPEC)
        r2 = stop_based_size(10_000, 0.5, 1.1000, 1.0950, SPEC)
        assert r1.volume == r2.volume


class TestRiskAuthority:
    def _authorize(self, risk: RiskAuthority, prop=None, acct=None, positions=None,
                   risk_map=None, exposure=None, entry=1.1000):
        return risk.authorize(prop or proposal(), acct or account(), SPEC,
                              positions or [], risk_map or {}, exposure, entry, TS)

    def test_clean_approval(self):
        risk = RiskAuthority(RiskLimits())
        v = self._authorize(risk)
        assert v.approved and v.volume > 0 and not v.veto_reasons

    def test_max_open_positions_veto(self):
        risk = RiskAuthority(RiskLimits(max_open_positions=1))
        pos = BrokerPosition("P1", "GBPUSD", "LONG", 0.1, 1.25, 1.24, None, TS, 902501)
        v = self._authorize(risk, positions=[pos])
        assert not v.approved and not v.checks["max_open_positions"]

    def test_per_symbol_cap_veto(self):
        risk = RiskAuthority(RiskLimits(max_positions_per_symbol=1))
        pos = BrokerPosition("P1", "EURUSD", "LONG", 0.1, 1.1, 1.09, None, TS, 902501)
        v = self._authorize(risk, positions=[pos])
        assert not v.approved and not v.checks["max_positions_per_symbol"]

    def test_daily_trade_cap(self):
        risk = RiskAuthority(RiskLimits(max_daily_trades=2))
        risk.on_order_submitted(TS)
        risk.on_order_submitted(TS + 1)
        v = self._authorize(risk)
        assert not v.approved and not v.checks["daily_trade_cap"]

    def test_order_rate_cap(self):
        risk = RiskAuthority(RiskLimits(max_orders_per_minute=2))
        for i in range(3):
            risk.on_order_submitted(TS + i)
        v = self._authorize(risk)
        assert not v.checks["order_rate"]

    def test_open_risk_cap(self):
        risk = RiskAuthority(RiskLimits(max_open_risk_pct=1.0))
        pos = BrokerPosition("P1", "GBPUSD", "LONG", 0.1, 1.25, 1.24, None, TS, 902501)
        v = self._authorize(risk, positions=[pos], risk_map={"P1": 90.0})  # 0.9% open
        assert not v.approved and not v.checks["max_open_risk"]

    def test_currency_exposure_cap(self):
        risk = RiskAuthority(RiskLimits(max_currency_exposure_pct=1.0))
        exp = ExposureReport(envelope=AgentEnvelope(agent_id="t", ts_utc=TS),
                             currency_exposure={"EUR": 0.9})
        v = self._authorize(risk, exposure=exp)
        assert not v.approved
        assert any("EUR exposure" in r for r in v.veto_reasons)

    def test_correlated_exposure_cap(self):
        risk = RiskAuthority(RiskLimits(max_correlated_exposure_pct=0.6))
        pos = BrokerPosition("P1", "GBPUSD", "LONG", 0.1, 1.25, 1.24, None, TS, 902501)
        exp = ExposureReport(envelope=AgentEnvelope(agent_id="t", ts_utc=TS),
                             correlated_clusters=[["EURUSD", "GBPUSD"]])
        v = self._authorize(risk, positions=[pos], risk_map={"P1": 50.0}, exposure=exp)
        assert not v.approved and not v.checks.get("correlated_exposure", True)

    def test_margin_utilization_cap(self):
        risk = RiskAuthority(RiskLimits(max_margin_utilization_pct=10.0))
        acct = account(balance=10_000, margin=990.0)
        v = self._authorize(risk, acct=acct)
        assert not v.approved and not v.checks["margin_utilization"]

    def test_insufficient_free_margin(self):
        risk = RiskAuthority(RiskLimits())
        acct = account(balance=10_000, equity=10_000, margin=9_990)
        v = self._authorize(risk, acct=acct)
        assert not v.approved

    def test_stale_data_veto(self):
        risk = RiskAuthority(RiskLimits(stale_data_seconds=30))
        v = risk.authorize(proposal(), account(), SPEC, [], {}, None, 1.1, TS,
                           data_age_s=60.0)
        assert not v.approved and not v.checks["data_fresh"]

    def test_quarantine_vetoes(self):
        risk = RiskAuthority(RiskLimits())
        risk.quarantine_strategy("strategy.test")
        assert not self._authorize(risk).approved
        risk2 = RiskAuthority(RiskLimits())
        risk2.quarantine_symbol("EURUSD")
        assert not self._authorize(risk2).approved


class TestBreakers:
    def test_daily_loss_breaker(self):
        risk = RiskAuthority(RiskLimits(max_daily_loss_pct=2.0))
        risk.on_trade_closed(-250.0, TS)
        b = risk.evaluate_breakers(account(), data_age_s=0, ts=TS)
        assert b.tripped and b.name == "daily_loss"
        # a tripped breaker must veto subsequent authorizations
        v = risk.authorize(proposal(), account(), SPEC, [], {}, None, 1.1, TS)
        assert not v.approved and v.breaker_tripped == "daily_loss"

    def test_weekly_loss_breaker(self):
        risk = RiskAuthority(RiskLimits(max_daily_loss_pct=50.0, max_weekly_loss_pct=5.0))
        risk.on_trade_closed(-300.0, TS)
        risk.on_trade_closed(-300.0, TS + 86400)     # next day, same ISO week? ensure roll
        b = risk.evaluate_breakers(account(), data_age_s=0, ts=TS + 86400)
        assert b.tripped and b.name == "weekly_loss"

    def test_drawdown_breaker(self):
        risk = RiskAuthority(RiskLimits(max_drawdown_pct=10.0))
        risk.evaluate_breakers(account(equity=10_000), data_age_s=0, ts=TS)
        b = risk.evaluate_breakers(account(equity=8_900), data_age_s=0, ts=TS + 10)
        assert b.tripped and b.name == "max_drawdown"

    def test_consecutive_loss_breaker(self):
        risk = RiskAuthority(RiskLimits(consecutive_loss_breaker=3, max_daily_loss_pct=99.0))
        for i in range(3):
            risk.on_trade_closed(-1.0, TS + i)
        b = risk.evaluate_breakers(account(), data_age_s=0, ts=TS + 10)
        assert b.tripped and b.name == "consecutive_losses"

    def test_win_resets_consecutive_losses(self):
        risk = RiskAuthority(RiskLimits(consecutive_loss_breaker=3, max_daily_loss_pct=99.0))
        risk.on_trade_closed(-1.0, TS)
        risk.on_trade_closed(-1.0, TS + 1)
        risk.on_trade_closed(+1.0, TS + 2)
        risk.on_trade_closed(-1.0, TS + 3)
        b = risk.evaluate_breakers(account(), data_age_s=0, ts=TS + 10)
        assert not b.tripped

    def test_slippage_breaker(self):
        risk = RiskAuthority(RiskLimits(abnormal_slippage_points=40, abnormal_slippage_count=2))
        risk.on_slippage(50, TS)
        risk.on_slippage(60, TS + 1)
        b = risk.evaluate_breakers(account(), data_age_s=0, ts=TS + 2)
        assert b.tripped and b.name == "abnormal_slippage"

    def test_execution_error_breaker(self):
        risk = RiskAuthority(RiskLimits(execution_error_breaker=2))
        risk.on_execution_error(TS)
        risk.on_execution_error(TS + 1)
        b = risk.evaluate_breakers(account(), data_age_s=0, ts=TS + 2)
        assert b.tripped and b.name == "execution_errors"

    def test_stale_data_breaker(self):
        risk = RiskAuthority(RiskLimits(stale_data_seconds=30))
        b = risk.evaluate_breakers(account(), data_age_s=100, ts=TS)
        assert b.tripped and b.name == "stale_data"

    def test_news_breaker(self):
        risk = RiskAuthority(RiskLimits())
        b = risk.evaluate_breakers(account(), data_age_s=0, ts=TS, news_breaker_active=True)
        assert b.tripped and b.name == "news_event"

    def test_day_rollover_resets_counters(self):
        risk = RiskAuthority(RiskLimits(max_daily_trades=1))
        risk.on_order_submitted(TS)
        assert risk.counters.trades_today == 1
        risk.on_order_submitted(TS + 86400 + 60)
        assert risk.counters.trades_today == 1        # new day restarted at 1

    def test_emergency_flatten_flag(self):
        risk = RiskAuthority(RiskLimits())
        risk.request_emergency_flatten("test")
        assert risk.emergency_flatten_requested
        assert risk.breaker.tripped

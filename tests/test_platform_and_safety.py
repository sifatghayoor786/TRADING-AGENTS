"""Config validation, live-mode interlocks, ledger integrity, self-audit,
models/validation, calendar, exposure, telegram and attribution."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aegis_omega.audit.selfaudit import SelfAuditAgent
from aegis_omega.broker.base import BrokerPosition, ClosedTrade
from aegis_omega.core.config import (
    BUILTIN_PROFILES,
    LIVE_CONFIRM_PHRASE,
    Profile,
    Settings,
    load_profile,
)
from aegis_omega.core.errors import ConfigError, LiveInterlockError
from aegis_omega.core.logging import mask_secrets
from aegis_omega.events.calendar import EconomicEvent, EconomicEventAgent
from aegis_omega.models.linear import GradientBoostedStumps, LogisticModel
from aegis_omega.models.registry import ModelRegistry
from aegis_omega.models.validation import (
    auc_score,
    psi_drift,
    purged_kfold_indices,
    validate_model,
)
from aegis_omega.portfolio.exposure import ExposureAgent
from aegis_omega.reporting.attribution import AttributionAgent

TS = 1_700_000_000.0


class TestConfigAndInterlocks:
    def test_default_mode_is_paper(self, monkeypatch):
        monkeypatch.delenv("AEGIS_MODE", raising=False)
        s = Settings(_env_file=None)
        assert s.mode.value == "PAPER"

    def test_live_blocked_without_enable_flag(self):
        with pytest.raises(LiveInterlockError, match="AEGIS_ENABLE_LIVE"):
            Settings(_env_file=None, mode="LIVE", live_confirm_phrase=LIVE_CONFIRM_PHRASE,
                     api_admin_token="x")

    def test_live_blocked_without_phrase(self):
        with pytest.raises(LiveInterlockError, match="CONFIRM_PHRASE"):
            Settings(_env_file=None, mode="LIVE", enable_live=True, api_admin_token="x")

    def test_live_blocked_with_investor_password(self):
        with pytest.raises(LiveInterlockError, match="investor"):
            Settings(_env_file=None, mode="LIVE", enable_live=True,
                     live_confirm_phrase=LIVE_CONFIRM_PHRASE, api_admin_token="x",
                     mt5_investor_password=True)

    def test_live_allowed_with_all_interlocks(self):
        s = Settings(_env_file=None, mode="LIVE", enable_live=True,
                     live_confirm_phrase=LIVE_CONFIRM_PHRASE, api_admin_token="tok")
        assert s.mode.value == "LIVE"

    def test_high_throughput_profile_blocked_in_live(self):
        s = Settings(_env_file=None, mode="LIVE", enable_live=True,
                     live_confirm_phrase=LIVE_CONFIRM_PHRASE, api_admin_token="tok",
                     profile="HIGH_THROUGHPUT_RESEARCH")
        with pytest.raises(ConfigError, match="HIGH_THROUGHPUT_RESEARCH"):
            s.assert_profile_allowed()

    def test_secrets_masked(self):
        s = Settings(_env_file=None, mt5_password="hunter2", telegram_bot_token="123:abc")
        masked = s.masked()
        assert masked["mt5_password"] == "***MASKED***"
        assert masked["telegram_bot_token"] == "***MASKED***"
        assert "hunter2" not in json.dumps(masked)

    def test_log_masking(self):
        assert "hunter2" not in mask_secrets('password="hunter2"')
        assert "tok123" not in mask_secrets("token: tok123")

    def test_all_profiles_valid(self):
        for p in Profile:
            cfg = load_profile(p)
            assert cfg.symbols and cfg.max_daily_trades > 0

    def test_high_throughput_capacity_not_quota(self):
        cfg = BUILTIN_PROFILES[Profile.HIGH_THROUGHPUT_RESEARCH]
        assert cfg.max_daily_trades >= 300                   # capacity ceiling exists
        assert cfg.min_confidence > 0.5                      # thresholds never zeroed


class TestLedger:
    def test_idempotency_unique_index(self, ledger):
        from tests.test_execution_and_broker import order
        o = order(key="K1")
        assert ledger.try_record_order(TS, o)
        assert not ledger.try_record_order(TS, o)            # duplicate blocked

    def test_trade_roundtrip_and_outcomes(self, ledger):
        t = ClosedTrade("P1", "EURUSD", "LONG", 0.1, 1.1, 1.11, TS, TS + 60,
                        gross_pnl=100.0, commission=0.6, swap=0.0, slippage_points=1.0,
                        strategy_id="strategy.test")
        ledger.record_trade(t, mode="PAPER", strategy_id="strategy.test",
                            regime="STRONG_TREND", session="LONDON")
        wins, losses = ledger.strategy_outcomes("strategy.test", "EURUSD",
                                                "STRONG_TREND", "LONDON")
        assert wins == 1 and losses == 0

    def test_schema_version_recorded(self, ledger):
        rows = ledger.query("SELECT version FROM schema_version")
        assert rows and rows[0]["version"] == 1

    def test_config_snapshot(self, ledger):
        ledger.record_config(TS, {"mode": "PAPER"})
        assert len(ledger.query("SELECT * FROM configs")) == 1


class TestSelfAudit:
    def test_clean_ledger_passes(self, ledger):
        report = SelfAuditAgent(ledger).run(TS)
        assert not report.critical

    def test_hidden_martingale_detected_and_quarantined(self, ledger):
        from aegis_omega.risk.authority import RiskAuthority
        from aegis_omega.risk.limits import RiskLimits
        risk = RiskAuthority(RiskLimits())
        vol = 0.1
        for i in range(12):
            pnl = -10.0                                       # constant losses
            ledger.record_trade(
                ClosedTrade(f"P{i}", "EURUSD", "LONG", vol, 1.1, 1.09, TS + i * 60,
                            TS + i * 60 + 30, pnl, 0.5, 0.0, 1.0,
                            strategy_id="strategy.mart"),
                strategy_id="strategy.mart")
            vol *= 2                                          # martingale escalation
        report = SelfAuditAgent(ledger, risk_authority=risk).run(TS + 10_000)
        assert any(f.category == "hidden_martingale" for f in report.critical)
        assert "strategy.mart" in risk.quarantined_strategies

    def test_unauthorized_live_detected(self, ledger):
        report = SelfAuditAgent(ledger).run(TS, mode="LIVE", live_authorized=False)
        assert any(f.category == "unauthorized_live" for f in report.critical)

    def test_impossible_execution_detected(self, ledger):
        ledger.record_trade(
            ClosedTrade("PX", "EURUSD", "LONG", 0.1, 1.1, 1.11, TS + 100, TS,  # closes before open
                        10.0, 0.5, 0.0, 1.0, strategy_id="s"))
        report = SelfAuditAgent(ledger).run(TS)
        assert any(f.category == "impossible_execution" for f in report.critical)

    def test_feature_leakage_probe(self):
        rng = np.random.default_rng(1)
        future = rng.normal(size=200)
        finding = SelfAuditAgent.check_feature_lookahead(future * 1.0001, future)
        assert finding is not None and finding.category == "label_leakage"
        clean = SelfAuditAgent.check_feature_lookahead(rng.normal(size=200), future)
        assert clean is None


class TestModels:
    def _make_data(self, n=600, seed=3):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 4))
        logits = 1.2 * X[:, 0] - 0.8 * X[:, 2]
        y = (logits + rng.normal(scale=0.8, size=n) > 0).astype(float)
        return X, y

    def test_logistic_learns_signal(self):
        X, y = self._make_data()
        m = LogisticModel().fit(X[:400], y[:400])
        assert auc_score(y[400:], m.predict_proba(X[400:])) > 0.7

    def test_gb_stumps_learn_signal(self):
        X, y = self._make_data()
        m = GradientBoostedStumps(n_rounds=40).fit(X[:400], y[:400])
        assert auc_score(y[400:], m.predict_proba(X[400:])) > 0.65

    def test_purged_kfold_no_overlap(self):
        folds = purged_kfold_indices(200, n_folds=4, horizon=5, embargo=10)
        for train, test in folds:
            t0, t1 = test[0], test[-1]
            # no training sample inside [t0 - horizon, t1 + embargo]
            assert not np.any((train >= t0 - 5) & (train <= t1 + 10))

    def test_validation_rejects_noise(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(500, 4))
        y = rng.integers(0, 2, size=500).astype(float)
        report = validate_model(lambda: LogisticModel(), X, y)
        assert report.mean_auc < 0.6                        # noise stays near chance

    def test_registry_gates_on_baseline(self, ledger):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(500, 4))
        y = rng.integers(0, 2, size=500).astype(float)
        registry = ModelRegistry(ledger, min_auc=0.53)
        model, report = registry.train_and_register("logistic", X, y, "fv1", TS)
        assert model is None                                # noise model refused

    def test_registry_champion_challenger_rollback(self, ledger):
        X, y = self._make_data()
        registry = ModelRegistry(ledger, min_auc=0.52)
        m1, _ = registry.train_and_register("logistic", X, y, "fv1", TS)
        assert m1 is not None
        registry.promote(m1.model_id, TS)
        m2, _ = registry.train_and_register("gb_stumps", X, y, "fv1", TS + 10)
        assert m2 is not None
        registry.promote(m2.model_id, TS + 20)
        assert registry.champion().model_id == m2.model_id
        rolled = registry.rollback(TS + 30)
        assert rolled == m1.model_id
        assert registry.champion().model_id == m1.model_id

    def test_psi_drift_detects_shift(self):
        rng = np.random.default_rng(2)
        base = rng.normal(size=1000)
        assert psi_drift(base, rng.normal(size=500)) < 0.1
        assert psi_drift(base, rng.normal(loc=2.0, size=500)) > 0.25


class TestCalendar:
    class FakeProvider:
        def __init__(self, events):
            self._events = events
        def name(self):
            return "fake"
        def fetch(self):
            return self._events

    def _agent(self, events, **kw):
        agent = EconomicEventAgent(provider=self.FakeProvider(events),
                                   block_before_s=1200, block_after_s=900, **kw)
        agent.refresh(TS)
        return agent

    def test_pre_event_block(self):
        ev = EconomicEvent("E1", TS + 600, "USD", "NFP", "HIGH", "fake")
        agent = self._agent([ev])
        assert agent.status("EURUSD", now=TS).blocked
        assert agent.status("EURGBP", now=TS).blocked is False    # no USD leg

    def test_post_event_block_and_release(self):
        ev = EconomicEvent("E1", TS - 300, "EUR", "ECB", "HIGH", "fake")
        agent = self._agent([ev])
        assert agent.status("EURUSD", now=TS).blocked
        assert not agent.status("EURUSD", now=TS + 2000).blocked

    def test_metals_react_to_usd(self):
        ev = EconomicEvent("E1", TS + 600, "USD", "CPI", "HIGH", "fake")
        agent = self._agent([ev])
        assert agent.status("XAUUSD", now=TS).blocked

    def test_provider_outage_fail_open_and_closed(self):
        agent = EconomicEventAgent(provider=None, fail_closed=False)
        assert not agent.status("EURUSD", now=TS).blocked
        agent_fc = EconomicEventAgent(provider=None, fail_closed=True)
        st = agent_fc.status("EURUSD", now=TS)
        assert st.blocked and st.provider_degraded

    def test_medium_impact_not_blocking(self):
        ev = EconomicEvent("E1", TS + 600, "USD", "minor", "MEDIUM", "fake")
        agent = self._agent([ev])
        assert not agent.status("EURUSD", now=TS).blocked


class TestExposure:
    def test_currency_netting(self):
        agent = ExposureAgent()
        positions = [
            BrokerPosition("P1", "EURUSD", "LONG", 0.1, 1.1, None, None, TS, 1),
            BrokerPosition("P2", "USDJPY", "LONG", 0.1, 150, None, None, TS, 1),
        ]
        report = agent.report(positions, {"P1": 50.0, "P2": 50.0}, equity=10_000)
        # long EURUSD: +EUR -USD; long USDJPY: +USD -JPY -> USD nets to 0
        assert report.currency_exposure["USD"] == pytest.approx(0.0)
        assert report.currency_exposure["EUR"] == pytest.approx(0.5)
        assert report.currency_exposure["JPY"] == pytest.approx(-0.5)
        assert report.gross_exposure_pct == pytest.approx(1.0)

    def test_correlated_cluster_detection(self):
        agent = ExposureAgent(correlation_threshold=0.9)
        rng = np.random.default_rng(4)
        base = np.cumsum(rng.normal(size=100)) + 100
        for i in range(100):
            agent.on_close_price("EURUSD", float(base[i]))
            agent.on_close_price("GBPUSD", float(base[i] * 1.1))     # perfectly correlated
            agent.on_close_price("USDJPY", float(100 + rng.normal()))
        clusters = agent.clusters(["EURUSD", "GBPUSD", "USDJPY"])
        assert ["EURUSD", "GBPUSD"] in clusters


class TestAttribution:
    def test_summary_from_ledger_only(self, ledger):
        attr = AttributionAgent(ledger)
        empty = attr.summary()
        assert empty.n_trades == 0 and empty.net_pnl == 0.0   # nothing invented
        for i, pnl in enumerate((100.0, -50.0, 30.0)):
            ledger.record_trade(
                ClosedTrade(f"P{i}", "EURUSD", "LONG", 0.1, 1.1, 1.11, TS, TS + 60,
                            pnl, 1.0, 0.0, 1.0, strategy_id="s1"),
                mode="PAPER", strategy_id="s1")
        s = attr.summary(mode="PAPER")
        assert s.n_trades == 3
        assert s.net_pnl == pytest.approx(100 - 1 - 50 - 1 + 30 - 1)
        assert s.win_rate == pytest.approx(2 / 3, abs=1e-3)
        assert s.profit_factor > 1

    def test_breakdown_dimensions(self, ledger):
        ledger.record_trade(
            ClosedTrade("P1", "EURUSD", "LONG", 0.1, 1.1, 1.11, TS, TS + 60,
                        10.0, 0.5, 0.0, 1.0, strategy_id="s1"),
            mode="PAPER", strategy_id="s1", regime="RANGE", session="LONDON")
        attr = AttributionAgent(ledger)
        assert "s1" in attr.breakdown("strategy_id")
        assert "RANGE" in attr.breakdown("regime")
        assert "LONDON" in attr.breakdown("session")

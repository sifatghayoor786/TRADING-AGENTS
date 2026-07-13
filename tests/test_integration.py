"""End-to-end integration: backtest engine with costs, walk-forward,
multi-symbol orchestrator concurrency, API endpoints and controls,
telegram command auth, and platform assembly."""

from __future__ import annotations

import asyncio
import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from aegis_omega.api.app import create_app
from aegis_omega.backtest.engine import BacktestConfig, BacktestEngine
from aegis_omega.backtest.vectorized import evaluate_signals
from aegis_omega.backtest.walkforward import bootstrap_ci, monte_carlo_resample, walk_forward
from aegis_omega.core.config import Settings
from aegis_omega.data.synthetic import synthetic_m1
from aegis_omega.database.ledger import Ledger
from aegis_omega.ops.telegram import TelegramClient, TelegramOps
from aegis_omega.platform_assembly import build_platform
from aegis_omega.reporting.attribution import AttributionAgent


@pytest.fixture(scope="module")
def backtest_result():
    bars = synthetic_m1(n=3000, seed=7)
    ledger = Ledger(":memory:")
    cfg = BacktestConfig(symbol="EURUSD", warmup_bars=400, evaluation_stride_bars=5,
                         min_confidence=0.5, max_uncertainty=0.5, run_label="itest")
    result = BacktestEngine(cfg, ledger=ledger).run(bars)
    return result, ledger


class TestBacktestEngine:
    def test_full_chain_produces_trades(self, backtest_result):
        result, _ = backtest_result
        assert result.bars_processed == 3000
        assert result.proposals > 0
        assert result.orders_accepted > 0
        assert result.trades_closed > 0

    def test_costs_accounted(self, backtest_result):
        result, ledger = backtest_result
        trades = ledger.trades(run_label="itest")
        assert all(t["commission"] > 0 for t in trades)       # every trade paid commission
        summary = AttributionAgent(ledger).summary(mode="BACKTEST", run_label="itest")
        assert summary.commissions > 0
        assert summary.net_pnl == pytest.approx(
            summary.gross_pnl - summary.commissions + summary.swaps, abs=0.05)

    def test_rejections_have_reasons(self, backtest_result):
        result, ledger = backtest_result
        rows = ledger.query(
            "SELECT rejection_reason FROM decisions WHERE action='REJECT' LIMIT 20")
        assert all(r["rejection_reason"] for r in rows)

    def test_every_order_has_risk_approval(self, backtest_result):
        """No-bypass: every accepted order maps to an approving risk check."""
        _, ledger = backtest_result
        orphans = ledger.query(
            "SELECT o.idempotency_key FROM orders o JOIN decisions d"
            " ON o.decision_id = d.decision_id LEFT JOIN risk_checks r"
            " ON json_extract(d.payload, '$.proposal_id') = r.proposal_id"
            " WHERE r.approved IS NULL OR r.approved = 0")
        assert orphans == []

    def test_no_lookahead_decisions(self, backtest_result):
        """A decision can never reference a signal bar that opens at/after
        the decision timestamp."""
        _, ledger = backtest_result
        rows = ledger.query("SELECT ts, payload FROM decisions")
        for r in rows:
            payload = json.loads(r["payload"])
            assert payload["signal_bar_time"] < r["ts"]

    def test_deterministic_replay(self):
        bars = synthetic_m1(n=1200, seed=13)
        results = []
        for _ in range(2):
            cfg = BacktestConfig(symbol="EURUSD", warmup_bars=400,
                                 evaluation_stride_bars=5, run_label="det")
            results.append(BacktestEngine(cfg, ledger=Ledger(":memory:")).run(bars))
        assert results[0].proposals == results[1].proposals
        assert results[0].orders_accepted == results[1].orders_accepted
        assert results[0].final_balance == pytest.approx(results[1].final_balance)


class TestWalkForwardAndStats:
    def test_walk_forward_windows_labeled(self):
        bars = synthetic_m1(n=2400, seed=9)
        report = walk_forward(bars, BacktestConfig(symbol="EURUSD", run_label="wf",
                                                   warmup_bars=300),
                              n_windows=2)
        assert report.label == "WALK_FORWARD"
        assert len(report.windows) == 2

    def test_monte_carlo_shapes(self):
        mc = monte_carlo_resample([10, -5, 8, -3, 12, -7], n_paths=200)
        assert mc["n_trades"] == 6
        assert mc["terminal_p05"] <= mc["terminal_p50"] <= mc["terminal_p95"]
        assert 0 <= mc["prob_negative"] <= 1

    def test_bootstrap_ci_contains_point(self):
        ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
        assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]

    def test_vectorized_costs_reduce_pnl(self):
        rng = np.random.default_rng(3)
        close = np.cumsum(rng.normal(size=500)) * 1e-4 + 1.1
        signal = np.zeros(500)
        signal[::25] = 1
        cheap = evaluate_signals(close, signal, 1e-5, spread_points=0)
        costly = evaluate_signals(close, signal, 1e-5, spread_points=30)
        assert costly.mean_net_points < cheap.mean_net_points


class TestPlatformAssembly:
    def _settings(self, **kw):
        return Settings(_env_file=None, api_admin_token="test-token", **kw)

    def test_paper_platform_builds_on_simulator(self):
        platform = build_platform(self._settings())
        assert platform.settings.mode.value == "PAPER"
        assert platform.orchestrator.pipelines            # symbols resolved
        assert platform.adapter.account().is_demo

    def test_multi_symbol_concurrent_workers(self):
        """Orchestrator runs one async worker per symbol concurrently."""
        platform = build_platform(self._settings())

        async def run():
            await platform.orchestrator.start()
            assert platform.orchestrator.state.value == "RUNNING"
            symbols = set(platform.orchestrator.pipelines)
            task_names = set(platform.orchestrator._tasks) - {"_monitor", "_feed"}
            assert task_names == symbols and len(symbols) >= 5
            await asyncio.sleep(0.05)
            await platform.orchestrator.stop()
            assert platform.orchestrator.state.value == "HALTED"

        asyncio.run(run())


class TestAPI:
    @pytest.fixture()
    def client(self):
        platform = build_platform(Settings(_env_file=None, api_admin_token="tok"))
        app = create_app(platform)
        return TestClient(app)

    def test_status_endpoint(self, client):
        r = client.get("/api/status")
        assert r.status_code == 200
        body = r.json()
        assert body["mode"] == "PAPER"
        assert "account" in body and "balance" in body["account"]

    def test_dashboard_served(self, client):
        r = client.get("/")
        assert r.status_code == 200 and "AEGIS" in r.text

    def test_agents_endpoint(self, client):
        agents = client.get("/api/agents").json()
        assert len(agents) >= 20
        assert all("agent_id" in a and "health" in a for a in agents)

    def test_controls_require_token(self, client):
        assert client.post("/api/control/pause").status_code == 401
        assert client.post("/api/control/pause",
                           headers={"X-Aegis-Admin-Token": "wrong"}).status_code == 401
        assert client.post("/api/control/pause",
                           headers={"X-Aegis-Admin-Token": "tok"}).status_code == 200

    def test_close_all_requires_confirmation(self, client):
        r = client.post("/api/control/close_all", headers={"X-Aegis-Admin-Token": "tok"})
        assert r.status_code == 400
        r = client.post("/api/control/close_all", params={"confirm": "CLOSE ALL POSITIONS"},
                        headers={"X-Aegis-Admin-Token": "tok"})
        assert r.status_code == 200

    def test_live_activation_blocked_via_api(self, client):
        r = client.post("/api/control/live", headers={"X-Aegis-Admin-Token": "tok"})
        assert r.status_code == 403
        assert "cannot be activated via the API" in r.json()["detail"]

    def test_performance_endpoint_empty_ledger(self, client):
        body = client.get("/api/performance").json()
        assert body["summary"]["n_trades"] == 0              # nothing fabricated


class TestTelegram:
    def _ops(self, platform=None):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"ok": True, "result": []})
        client = TelegramClient("123:abc", transport=httpx.MockTransport(handler))
        return TelegramOps(client, admin_chat_id="42", platform=platform)

    def test_unauthorized_chat_silenced(self):
        ops = self._ops()
        assert ops.handle_command("999", "/status") == ""

    def test_destructive_requires_confirmation(self):
        platform = build_platform(Settings(_env_file=None, api_admin_token="t"))
        ops = self._ops(platform)
        reply = ops.handle_command("42", "/close_all", now=1000.0)
        assert "confirm" in reply.lower()
        assert platform.adapter.positions() == []            # nothing closed yet
        done = ops.handle_command("42", "/confirm_close_all", now=1030.0)
        assert "closed" in done

    def test_confirmation_expires(self):
        platform = build_platform(Settings(_env_file=None, api_admin_token="t"))
        ops = self._ops(platform)
        ops.handle_command("42", "/close_all", now=1000.0)
        reply = ops.handle_command("42", "/confirm_close_all", now=1100.0)
        assert "expired" in reply.lower() or "no pending" in reply.lower()

    def test_status_command(self):
        platform = build_platform(Settings(_env_file=None, api_admin_token="t"))
        ops = self._ops(platform)
        reply = ops.handle_command("42", "/status")
        assert "PAPER" in reply

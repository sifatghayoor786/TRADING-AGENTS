"""Simulated broker behaviour, execution agent idempotency/staleness,
fill reconciliation, restart recovery, emergency halt, EA bridge auth."""

from __future__ import annotations

import pytest

from aegis_omega.broker.sim_adapter import SimBrokerAdapter, SimConfig, make_spec
from aegis_omega.core.ids import idempotency_key, new_uuid
from aegis_omega.database.ledger import Ledger
from aegis_omega.execution.agent import ExecutionAgent
from aegis_omega.execution.bridge import EABridge, sign
from aegis_omega.messages.schemas import (
    Action,
    AgentEnvelope,
    BarMsg,
    Decision,
    Direction,
    OrderRequest,
    TickMsg,
)

TS = 1_700_000_000.0


def tick(bid=1.10000, ask=1.10008, ts=TS, symbol="EURUSD"):
    return TickMsg(symbol=symbol, ts_utc=ts, bid=bid, ask=ask)


def order(key=None, action=Action.OPEN_LONG, volume=0.10, stop=1.0950, target=1.1100,
          entry=None, symbol="EURUSD"):
    return OrderRequest(
        idempotency_key=key or new_uuid(), decision_id=new_uuid(), symbol=symbol,
        action=action, direction=Direction.LONG if "BUY" in action.value or action == Action.OPEN_LONG
        else Direction.SHORT,
        volume=volume, entry_price=entry, stop_price=stop, target_price=target, created_ts=TS,
    )


def decision(key=None, action=Action.OPEN_LONG, volume=0.1, ts=TS, stop=1.0950,
             target=1.1100, expiry=300.0):
    return Decision(
        envelope=AgentEnvelope(agent_id="supervisor.supreme", ts_utc=ts),
        decision_id=new_uuid(), idempotency_key=key or new_uuid(),
        action=action, symbol="EURUSD", volume=volume, stop_price=stop,
        target_price=target, expiry_s=expiry, risk_status="APPROVED",
        strategy_id="strategy.test", signal_bar_time=int(ts) - 60,
    )


class TestSimBroker:
    def test_market_fill_with_slippage_and_commission(self, sim_broker):
        res = sim_broker.submit(order())
        assert res.accepted and res.fill_price >= 1.10008    # ask + slippage
        acct = sim_broker.account()
        assert acct.balance < 10_000                         # commission charged

    def test_stop_loss_triggers_intrabar(self, sim_broker):
        res = sim_broker.submit(order(stop=1.0990, target=None))
        assert res.accepted
        bar = BarMsg(symbol="EURUSD", timeframe="M1", ts_open=int(TS) + 60,
                     open=1.1000, high=1.1005, low=1.0980, close=1.0995)
        sim_broker.process_bar(bar)
        closed = sim_broker.closed_trades_since(0)
        assert len(closed) == 1 and closed[0].reason == "stop_loss"
        assert closed[0].exit_price == pytest.approx(1.0990)

    def test_take_profit_triggers(self, sim_broker):
        res = sim_broker.submit(order(stop=1.0900, target=1.1010))
        assert res.accepted
        sim_broker.process_bar(BarMsg(symbol="EURUSD", timeframe="M1", ts_open=int(TS) + 60,
                                      open=1.1000, high=1.1020, low=1.0999, close=1.1015))
        closed = sim_broker.closed_trades_since(0)
        assert len(closed) == 1 and closed[0].reason == "take_profit"

    def test_pending_buy_stop_triggers(self, sim_broker):
        res = sim_broker.submit(order(action=Action.PLACE_BUY_STOP, entry=1.1010,
                                      stop=1.0990, target=None))
        assert res.accepted and len(sim_broker.pending_orders()) == 1
        sim_broker.set_tick(tick(bid=1.1012, ask=1.1013, ts=TS + 10))
        assert len(sim_broker.pending_orders()) == 0
        assert len(sim_broker.positions()) == 1

    def test_pending_wrong_side_rejected(self, sim_broker):
        res = sim_broker.submit(order(action=Action.PLACE_BUY_STOP, entry=1.0900,
                                      stop=1.0850, target=None))
        assert not res.accepted and "wrong side" in res.retcode_text

    def test_volume_normalization(self):
        spec = make_spec("EURUSD")
        assert spec.normalize_volume(0.005) == 0.0            # below min
        assert spec.normalize_volume(0.116) == pytest.approx(0.11)   # rounds DOWN
        assert spec.normalize_volume(1000) == 100.0           # capped at max

    def test_insufficient_margin_rejected(self, sim_broker):
        res = sim_broker.submit(order(volume=99.0, stop=1.0000, target=None))
        assert not res.accepted and res.retcode == 10019

    def test_stop_inside_stops_level_rejected(self, sim_broker):
        res = sim_broker.submit(order(stop=1.10005, target=None))
        assert not res.accepted and res.retcode == 10016

    def test_stopout_closes_worst_position(self):
        broker = SimBrokerAdapter(SimConfig(initial_balance=100.0, leverage=100, seed=1,
                                            slippage_std_points=0.0))
        broker.connect()
        broker.set_tick(tick())
        res = broker.submit(order(volume=0.05, stop=None, target=None))
        assert res.accepted
        # crash the price far enough to breach the stop-out margin level
        broker.set_tick(tick(bid=1.0800, ask=1.0801, ts=TS + 10))
        closed = broker.closed_trades_since(0)
        assert len(closed) == 1 and closed[0].reason == "stop_out"

    def test_partial_close(self, sim_broker):
        res = sim_broker.submit(order(volume=0.10, stop=1.09, target=None))
        out = sim_broker.close_position(res.position_id, volume=0.05)
        assert out.accepted
        assert sim_broker.positions()[0].volume == pytest.approx(0.05)
        assert len(sim_broker.closed_trades_since(0)) == 1

    def test_modify_respects_freeze_level(self, sim_broker):
        res = sim_broker.submit(order(stop=1.0900, target=None))
        out = sim_broker.modify_position(res.position_id, 1.09995, None)  # inside freeze
        assert not out.accepted

    def test_swap_applied_across_days(self, sim_broker):
        res = sim_broker.submit(order(stop=None, target=None))
        assert res.accepted
        sim_broker.set_tick(tick(ts=TS + 2 * 86400))
        pos = sim_broker.positions()[0]
        assert pos.swap < 0                                   # short-cost swap accrued


class TestExecutionAgent:
    def _agent(self, sim_broker, ledger):
        return ExecutionAgent(sim_broker, ledger)

    def test_duplicate_order_prevented(self, sim_broker, ledger):
        agent = self._agent(sim_broker, ledger)
        key = idempotency_key("EURUSD", "OPEN_LONG", "strategy.test", int(TS), "LONG")
        d1 = decision(key=key)
        d2 = decision(key=key)
        r1 = agent.execute(d1, TS)
        r2 = agent.execute(d2, TS)
        assert r1.accepted
        assert not r2.accepted and "duplicate" in r2.retcode_text
        assert len(sim_broker.positions()) == 1

    def test_stale_signal_rejected(self, sim_broker, ledger):
        agent = self._agent(sim_broker, ledger)
        d = decision(ts=TS - 1000)              # created long ago
        r = agent.execute(d, TS)
        assert not r.accepted and "stale" in r.retcode_text
        assert len(sim_broker.positions()) == 0

    def test_price_drift_rejected(self, sim_broker, ledger):
        agent = self._agent(sim_broker, ledger)
        r = agent.execute(decision(), TS, atr=0.0010, signal_price=1.0950)
        assert not r.accepted and "drifted" in r.retcode_text

    def test_unapproved_risk_rejected(self, sim_broker, ledger):
        agent = self._agent(sim_broker, ledger)
        d = decision()
        d = d.model_copy(update={"risk_status": "VETOED"})
        r = agent.execute(d, TS)
        assert not r.accepted and "risk" in r.retcode_text

    def test_spread_limit_rejected(self, sim_broker, ledger):
        agent = self._agent(sim_broker, ledger)
        sim_broker.set_tick(tick(bid=1.1000, ask=1.1010, ts=TS + 1))   # 100 points
        r = agent.execute(decision(), TS + 1, max_spread_points=20)
        assert not r.accepted and "spread" in r.retcode_text

    def test_broker_response_recorded(self, sim_broker, ledger):
        agent = self._agent(sim_broker, ledger)
        agent.execute(decision(), TS)
        assert len(ledger.query("SELECT * FROM broker_responses")) == 1
        assert len(ledger.query("SELECT * FROM fills")) == 1

    def test_reconciliation_resolves_and_flags(self, sim_broker, ledger):
        agent = self._agent(sim_broker, ledger)
        agent.execute(decision(), TS)
        # simulate crash: an order left in SUBMITTING with no broker response
        ghost = order(key="ghost-key-000")
        ledger.try_record_order(TS, ghost)
        report = agent.reconcile(TS + 10)
        assert "ghost-key-000" in report.unresolved_orders
        rows = ledger.query("SELECT status FROM orders WHERE idempotency_key='ghost-key-000'")
        assert rows[0]["status"] == "UNRESOLVED"
        assert report.broker_positions == 1

    def test_emergency_close_all_only_own_magic(self, sim_broker, ledger):
        agent = self._agent(sim_broker, ledger)
        agent.execute(decision(), TS)
        foreign = order(volume=0.05, stop=None, target=None)
        foreign = foreign.model_copy(update={"magic": 123456})
        sim_broker.submit(foreign)
        results = agent.emergency_close_all(TS + 5)
        assert len(results) == 1                              # only the AEGIS position
        remaining = sim_broker.positions()
        assert len(remaining) == 1 and remaining[0].magic == 123456

    def test_restart_recovery_duplicate_still_blocked(self, sim_broker, tmp_path):
        """Idempotency must survive a process restart (fresh ExecutionAgent,
        same ledger file)."""
        db = tmp_path / "led.db"
        led1 = Ledger(db)
        agent1 = ExecutionAgent(sim_broker, led1)
        key = "restart-test-key"
        assert agent1.execute(decision(key=key), TS).accepted
        led1.close()
        led2 = Ledger(db)
        agent2 = ExecutionAgent(sim_broker, led2)
        r = agent2.execute(decision(key=key), TS + 1)
        assert not r.accepted and "duplicate" in r.retcode_text


class TestEABridge:
    def test_signed_roundtrip(self, tmp_path):
        bridge = EABridge(tmp_path, shared_secret="topsecret")
        path = bridge.send_order(order(key="cmd-1"), ts=TS)
        import json
        envelope = json.loads(path.read_text())
        ok, why = EABridge.verify(envelope, "topsecret", seen_ids=set(), now=TS + 1)
        assert ok, why

    def test_bad_signature_rejected(self, tmp_path):
        bridge = EABridge(tmp_path, shared_secret="topsecret")
        path = bridge.send_order(order(key="cmd-2"), ts=TS)
        import json
        envelope = json.loads(path.read_text())
        ok, why = EABridge.verify(envelope, "WRONG", now=TS + 1)
        assert not ok and why == "bad signature"

    def test_stale_command_rejected(self, tmp_path):
        bridge = EABridge(tmp_path, shared_secret="s")
        path = bridge.send_order(order(key="cmd-3"), ts=TS)
        import json
        envelope = json.loads(path.read_text())
        ok, why = EABridge.verify(envelope, "s", max_age_s=30, now=TS + 100)
        assert not ok and why == "stale command"

    def test_duplicate_command_rejected(self, tmp_path):
        bridge = EABridge(tmp_path, shared_secret="s")
        path = bridge.send_order(order(key="cmd-4"), ts=TS)
        import json
        envelope = json.loads(path.read_text())
        seen: set[str] = set()
        assert EABridge.verify(envelope, "s", seen_ids=seen, now=TS + 1)[0]
        ok, why = EABridge.verify(envelope, "s", seen_ids=seen, now=TS + 2)
        assert not ok and why == "duplicate command"

    def test_tampered_body_rejected(self, tmp_path):
        bridge = EABridge(tmp_path, shared_secret="s")
        path = bridge.send_order(order(key="cmd-5", volume=0.1), ts=TS)
        import json
        envelope = json.loads(path.read_text())
        envelope["body"]["params"]["volume"] = 99.0           # tamper
        ok, why = EABridge.verify(envelope, "s", now=TS + 1)
        assert not ok and why == "bad signature"

    def test_signature_is_hmac(self):
        payload = {"a": 1}
        import hashlib
        import hmac as h
        expected = h.new(b"k", b'{"a":1}', hashlib.sha256).hexdigest()
        assert sign(payload, "k") == expected

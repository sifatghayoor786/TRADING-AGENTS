"""Immutable ledger store.

Append-only event sourcing over SQLite (WAL mode) with a schema-version
table for migrations. Every observation, debate, decision, risk check,
order, broker response, fill, closed trade, model registration, config
snapshot and audit event is recorded. A UNIQUE index on order
idempotency keys is the final line of defence against duplicate orders.

PostgreSQL: the SQL here is deliberately portable (TEXT/REAL/INTEGER,
no SQLite-only features beyond PRAGMAs); for production deployments the
same store can run on Postgres via a DB-API compatible connection — see
docs/OPERATIONS.md. The SQLite path is the one exercised by the test
suite in this repository.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL,
    applied_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_kind_ts ON events(kind, ts);
CREATE TABLE IF NOT EXISTS observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    agent_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_symbol_ts ON observations(symbol, ts);
CREATE TABLE IF NOT EXISTS debates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    proposal_id TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    approve INTEGER NOT NULL,
    weighted_score REAL NOT NULL,
    cost_ratio REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    decision_id TEXT NOT NULL UNIQUE,
    idempotency_key TEXT NOT NULL,
    action TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy_id TEXT,
    risk_status TEXT NOT NULL,
    rejection_reason TEXT,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS risk_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    proposal_id TEXT NOT NULL,
    approved INTEGER NOT NULL,
    veto_reasons TEXT,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    decision_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    action TEXT NOT NULL,
    volume REAL NOT NULL,
    status TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS broker_responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    idempotency_key TEXT NOT NULL,
    accepted INTEGER NOT NULL,
    retcode INTEGER,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    idempotency_key TEXT NOT NULL,
    position_id TEXT,
    fill_price REAL,
    volume REAL,
    slippage_points REAL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy_id TEXT,
    direction TEXT NOT NULL,
    volume REAL NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    open_ts REAL NOT NULL,
    close_ts REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    commission REAL NOT NULL,
    swap REAL NOT NULL,
    slippage_points REAL NOT NULL,
    mae_points REAL,
    mfe_points REAL,
    reason TEXT,
    regime TEXT,
    session TEXT,
    timeframe TEXT,
    confidence REAL,
    mode TEXT NOT NULL DEFAULT 'PAPER',
    run_label TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy_id, symbol);
CREATE TABLE IF NOT EXISTS positions_snapshot (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    model_id TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    status TEXT NOT NULL,
    metrics TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    masked_config TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    subject TEXT,
    detail TEXT NOT NULL,
    quarantine INTEGER NOT NULL DEFAULT 0
);
"""


class Ledger:
    """Thread-safe append-mostly store. One connection per Ledger instance;
    a lock serializes writes (SQLite handles reader concurrency via WAL)."""

    def __init__(self, path: str | Path = "aegis.db") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)
            cur = self._conn.execute("SELECT MAX(version) AS v FROM schema_version")
            row = cur.fetchone()
            if row["v"] is None:
                self._conn.execute(
                    "INSERT INTO schema_version(version, applied_ts) VALUES (?, ?)",
                    (SCHEMA_VERSION, time.time()),
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ #
    # Writers                                                             #
    # ------------------------------------------------------------------ #

    def _insert(self, sql: str, params: tuple) -> int:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return int(cur.lastrowid)

    def record_event(self, kind: str, source: str, payload: dict, ts: float) -> int:
        return self._insert(
            "INSERT INTO events(ts, kind, source, payload) VALUES (?,?,?,?)",
            (ts, kind, source, json.dumps(payload, default=str)),
        )

    def record_observation(self, ts: float, agent_id: str, symbol: str,
                           timeframe: str | None, kind: str, payload: dict) -> int:
        return self._insert(
            "INSERT INTO observations(ts, agent_id, symbol, timeframe, kind, payload) VALUES (?,?,?,?,?,?)",
            (ts, agent_id, symbol, timeframe, kind, json.dumps(payload, default=str)),
        )

    def record_debate(self, ts: float, debate) -> int:
        return self._insert(
            "INSERT INTO debates(ts, proposal_id, strategy_id, symbol, approve, weighted_score, cost_ratio, payload)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (ts, debate.proposal.proposal_id, debate.proposal.strategy_id, debate.proposal.symbol,
             int(debate.consensus.approve), debate.consensus.weighted_score, debate.cost_ratio,
             debate.model_dump_json()),
        )

    def record_decision(self, ts: float, decision) -> int:
        return self._insert(
            "INSERT INTO decisions(ts, decision_id, idempotency_key, action, symbol, strategy_id,"
            " risk_status, rejection_reason, payload) VALUES (?,?,?,?,?,?,?,?,?)",
            (ts, decision.decision_id, decision.idempotency_key, decision.action.value,
             decision.symbol, decision.strategy_id, decision.risk_status,
             decision.rejection_reason, decision.model_dump_json()),
        )

    def record_risk_check(self, ts: float, verdict) -> int:
        return self._insert(
            "INSERT INTO risk_checks(ts, proposal_id, approved, veto_reasons, payload) VALUES (?,?,?,?,?)",
            (ts, verdict.proposal_id, int(verdict.approved),
             json.dumps(verdict.veto_reasons), verdict.model_dump_json()),
        )

    def try_record_order(self, ts: float, request) -> bool:
        """Insert an order row keyed by idempotency key. Returns False when
        the key already exists — the caller MUST NOT submit to the broker."""
        try:
            self._insert(
                "INSERT INTO orders(ts, idempotency_key, decision_id, symbol, action, volume, status, payload)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (ts, request.idempotency_key, request.decision_id, request.symbol,
                 request.action.value, request.volume, "SUBMITTING", request.model_dump_json()),
            )
            return True
        except sqlite3.IntegrityError:
            return False

    def update_order_status(self, idempotency_key: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE orders SET status=? WHERE idempotency_key=?",
                               (status, idempotency_key))
            self._conn.commit()

    def record_broker_response(self, ts: float, result) -> int:
        return self._insert(
            "INSERT INTO broker_responses(ts, idempotency_key, accepted, retcode, payload) VALUES (?,?,?,?,?)",
            (ts, result.idempotency_key, int(result.accepted), result.retcode, result.model_dump_json()),
        )

    def record_fill(self, ts: float, result) -> int:
        return self._insert(
            "INSERT INTO fills(ts, idempotency_key, position_id, fill_price, volume, slippage_points, payload)"
            " VALUES (?,?,?,?,?,?,?)",
            (ts, result.idempotency_key, result.position_id, result.fill_price,
             result.filled_volume, result.slippage_points, result.model_dump_json()),
        )

    def record_trade(self, trade, mode: str = "PAPER", run_label: str = "",
                     strategy_id: str | None = None, regime: str | None = None,
                     session: str | None = None, timeframe: str | None = None,
                     confidence: float | None = None) -> int:
        return self._insert(
            "INSERT INTO trades(position_id, symbol, strategy_id, direction, volume, entry_price,"
            " exit_price, open_ts, close_ts, gross_pnl, commission, swap, slippage_points,"
            " mae_points, mfe_points, reason, regime, session, timeframe, confidence, mode, run_label)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (trade.position_id, trade.symbol, strategy_id or trade.strategy_id, trade.direction,
             trade.volume, trade.entry_price, trade.exit_price, trade.open_ts, trade.close_ts,
             trade.gross_pnl, trade.commission, trade.swap, trade.slippage_points,
             trade.mae_points, trade.mfe_points, trade.reason, regime, session, timeframe,
             confidence, mode, run_label),
        )

    def record_position_snapshot(self, ts: float, positions: list[dict]) -> int:
        return self._insert(
            "INSERT INTO positions_snapshot(ts, payload) VALUES (?,?)",
            (ts, json.dumps(positions, default=str)),
        )

    def record_model(self, ts: float, model_id: str, kind: str, feature_version: str,
                     status: str, metrics: dict, payload: dict) -> int:
        return self._insert(
            "INSERT INTO models(ts, model_id, kind, feature_version, status, metrics, payload)"
            " VALUES (?,?,?,?,?,?,?)",
            (ts, model_id, kind, feature_version, status,
             json.dumps(metrics, default=str), json.dumps(payload, default=str)),
        )

    def update_model_status(self, model_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE models SET status=? WHERE model_id=?", (status, model_id))
            self._conn.commit()

    def record_config(self, ts: float, masked_config: dict) -> int:
        return self._insert("INSERT INTO configs(ts, masked_config) VALUES (?,?)",
                            (ts, json.dumps(masked_config, default=str)))

    def record_audit(self, ts: float, severity: str, category: str, subject: str | None,
                     detail: str, quarantine: bool = False) -> int:
        return self._insert(
            "INSERT INTO audits(ts, severity, category, subject, detail, quarantine) VALUES (?,?,?,?,?,?)",
            (ts, severity, category, subject, detail, int(quarantine)),
        )

    # ------------------------------------------------------------------ #
    # Readers                                                             #
    # ------------------------------------------------------------------ #

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def order_exists(self, idempotency_key: str) -> bool:
        rows = self.query("SELECT 1 FROM orders WHERE idempotency_key=?", (idempotency_key,))
        return bool(rows)

    def open_order_keys(self) -> list[str]:
        return [r["idempotency_key"] for r in
                self.query("SELECT idempotency_key FROM orders WHERE status IN ('SUBMITTING','SUBMITTED')")]

    def trades(self, mode: str | None = None, run_label: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM trades WHERE 1=1"
        params: list = []
        if mode:
            sql += " AND mode=?"
            params.append(mode)
        if run_label is not None:
            sql += " AND run_label=?"
            params.append(run_label)
        return self.query(sql + " ORDER BY close_ts", tuple(params))

    def strategy_outcomes(self, strategy_id: str, symbol: str, regime: str, session: str) -> tuple[int, int]:
        rows = self.query(
            "SELECT SUM(CASE WHEN gross_pnl - commission + swap > 0 THEN 1 ELSE 0 END) AS wins,"
            " SUM(CASE WHEN gross_pnl - commission + swap <= 0 THEN 1 ELSE 0 END) AS losses"
            " FROM trades WHERE strategy_id=? AND symbol=? AND (regime=? OR regime IS NULL)"
            " AND (session=? OR session IS NULL)",
            (strategy_id, symbol, regime, session),
        )
        r = rows[0]
        return int(r["wins"] or 0), int(r["losses"] or 0)

    def audit_warnings(self, since_ts: float = 0.0, limit: int = 100) -> list[dict[str, Any]]:
        return self.query(
            "SELECT * FROM audits WHERE ts>=? ORDER BY ts DESC LIMIT ?", (since_ts, limit)
        )


class LedgerReliability:
    """ReliabilityProvider backed by the trade ledger."""

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    def outcomes(self, strategy_id: str, symbol: str, regime: str, session: str) -> tuple[int, int]:
        return self.ledger.strategy_outcomes(strategy_id, symbol, regime, session)

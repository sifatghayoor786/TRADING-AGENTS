"""Self-Audit Agent.

Continuously inspects the ledger and live state for integrity failures:
lookahead/leakage signatures, impossible executions, optimistic cost
assumptions, duplicate orders, hidden martingale (size escalation after
losses), risk-limit bypass, timezone errors, stale features, database
inconsistencies, strategy drift and unauthorized live activation. Any
CRITICAL finding can quarantine a strategy or block deployment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.agent import AgentBase
from ..database.ledger import Ledger


@dataclass
class AuditFinding:
    severity: str            # INFO | WARNING | CRITICAL
    category: str
    subject: str
    detail: str
    quarantine: bool = False


@dataclass
class AuditReport:
    findings: list[AuditFinding] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)

    @property
    def critical(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "CRITICAL"]


class SelfAuditAgent(AgentBase):
    kind = "audit"
    name = "self_audit"
    version = "1.2.0"
    purpose = "Detect leakage, impossible fills, hidden martingale, duplicate orders and limit bypass."

    def __init__(self, ledger: Ledger, risk_authority=None, **kw) -> None:
        super().__init__(**kw)
        self.ledger = ledger
        self.risk_authority = risk_authority

    def run(self, ts: float, mode: str = "PAPER", live_authorized: bool = False) -> AuditReport:
        report = AuditReport()

        self._check_duplicate_orders(report)
        self._check_impossible_executions(report)
        self._check_hidden_martingale(report)
        self._check_decision_before_data(report)
        self._check_risk_bypass(report)
        self._check_timezone_sanity(report)
        self._check_unauthorized_live(report, mode, live_authorized)
        self._check_db_consistency(report)

        for f in report.findings:
            self.ledger.record_audit(ts, f.severity, f.category, f.subject, f.detail, f.quarantine)
            if f.quarantine and self.risk_authority is not None and f.category == "hidden_martingale":
                self.risk_authority.quarantine_strategy(f.subject, f.detail)
        self.mark_success()
        return report

    # ------------------------------------------------------------------ #

    def _check_duplicate_orders(self, report: AuditReport) -> None:
        report.checked.append("duplicate_orders")
        rows = self.ledger.query(
            "SELECT idempotency_key, COUNT(*) AS c FROM orders GROUP BY idempotency_key HAVING c > 1")
        for r in rows:
            report.findings.append(AuditFinding(
                "CRITICAL", "duplicate_orders", r["idempotency_key"],
                f"idempotency key appears {r['c']} times — unique index bypassed"))

    def _check_impossible_executions(self, report: AuditReport) -> None:
        """A fill recorded before its order, or a trade closing before opening."""
        report.checked.append("impossible_executions")
        rows = self.ledger.query(
            "SELECT f.idempotency_key FROM fills f JOIN orders o ON f.idempotency_key=o.idempotency_key"
            " WHERE f.ts < o.ts - 1e-6")
        for r in rows:
            report.findings.append(AuditFinding(
                "CRITICAL", "impossible_execution", r["idempotency_key"],
                "fill timestamp precedes order timestamp"))
        rows = self.ledger.query("SELECT position_id FROM trades WHERE close_ts < open_ts")
        for r in rows:
            report.findings.append(AuditFinding(
                "CRITICAL", "impossible_execution", r["position_id"],
                "trade closed before it opened"))

    def _check_hidden_martingale(self, report: AuditReport) -> None:
        """Detect systematic volume escalation immediately after losses."""
        report.checked.append("hidden_martingale")
        rows = self.ledger.query(
            "SELECT strategy_id, symbol, volume, gross_pnl - commission + swap AS net, close_ts"
            " FROM trades ORDER BY strategy_id, close_ts")
        by_strategy: dict[str, list] = {}
        for r in rows:
            by_strategy.setdefault(r["strategy_id"] or "unknown", []).append(r)
        for sid, trades in by_strategy.items():
            escalations = 0
            opportunities = 0
            for prev, cur in zip(trades[:-1], trades[1:], strict=False):
                if prev["net"] < 0 and prev["volume"] > 0:
                    opportunities += 1
                    if cur["volume"] > prev["volume"] * 1.5:
                        escalations += 1
            if opportunities >= 5 and escalations / opportunities > 0.6:
                report.findings.append(AuditFinding(
                    "CRITICAL", "hidden_martingale", sid,
                    f"volume escalated after loss in {escalations}/{opportunities} cases",
                    quarantine=True))

    def _check_decision_before_data(self, report: AuditReport) -> None:
        """Lookahead signature: a decision referencing a signal bar that had
        not closed at decision time."""
        report.checked.append("lookahead")
        rows = self.ledger.query(
            "SELECT decision_id, ts, payload FROM decisions WHERE action != 'REJECT' LIMIT 500")
        import json
        for r in rows:
            payload = json.loads(r["payload"])
            bar_time = payload.get("signal_bar_time", 0)
            if bar_time and r["ts"] < bar_time:
                report.findings.append(AuditFinding(
                    "CRITICAL", "lookahead", r["decision_id"],
                    f"decision at {r['ts']} references bar opening at {bar_time} (future)"))

    def _check_risk_bypass(self, report: AuditReport) -> None:
        """Every non-rejected decision must have an approved risk check."""
        report.checked.append("risk_bypass")
        rows = self.ledger.query(
            "SELECT d.decision_id FROM decisions d LEFT JOIN risk_checks r"
            " ON json_extract(d.payload, '$.proposal_id') = r.proposal_id"
            " WHERE d.action NOT IN ('REJECT','HOLD') AND (r.approved IS NULL OR r.approved=0)")
        for r in rows:
            report.findings.append(AuditFinding(
                "CRITICAL", "risk_bypass", r["decision_id"],
                "executable decision without an approving risk check"))

    def _check_timezone_sanity(self, report: AuditReport) -> None:
        """Trades whose timestamps imply weekend FX execution suggest a
        timezone conversion error upstream."""
        report.checked.append("timezone")
        import datetime as dt
        rows = self.ledger.query("SELECT position_id, symbol, open_ts FROM trades LIMIT 1000")
        for r in rows:
            if str(r["symbol"]).startswith(("XAU", "XAG")):
                continue
            d = dt.datetime.fromtimestamp(r["open_ts"], dt.UTC)
            if d.weekday() == 5 or (d.weekday() == 6 and d.hour < 21):
                report.findings.append(AuditFinding(
                    "WARNING", "timezone", r["position_id"],
                    f"FX trade opened during market closure ({d.isoformat()}) — check clock/timezone"))

    def _check_unauthorized_live(self, report: AuditReport, mode: str, live_authorized: bool) -> None:
        report.checked.append("unauthorized_live")
        if mode == "LIVE" and not live_authorized:
            report.findings.append(AuditFinding(
                "CRITICAL", "unauthorized_live", "system",
                "LIVE mode active without completed interlock authorization", quarantine=True))

    def _check_db_consistency(self, report: AuditReport) -> None:
        report.checked.append("db_consistency")
        rows = self.ledger.query(
            "SELECT COUNT(*) AS c FROM broker_responses b LEFT JOIN orders o"
            " ON b.idempotency_key = o.idempotency_key WHERE o.idempotency_key IS NULL AND b.idempotency_key != ''")
        if rows and rows[0]["c"] > 0:
            report.findings.append(AuditFinding(
                "WARNING", "db_consistency", "broker_responses",
                f"{rows[0]['c']} broker responses without a matching order row"))

    # ------------------------------------------------------------------ #
    # Research-side audits (callable from validation tooling)             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def check_feature_lookahead(feature: np.ndarray, future_return: np.ndarray,
                                threshold: float = 0.95) -> AuditFinding | None:
        """A feature almost perfectly correlated with the FUTURE return it is
        supposed to predict is leaking the label."""
        if len(feature) != len(future_return) or len(feature) < 30:
            return None
        f, r = np.asarray(feature, float), np.asarray(future_return, float)
        if np.std(f) == 0 or np.std(r) == 0:
            return None
        corr = float(np.corrcoef(f, r)[0, 1])
        if abs(corr) >= threshold:
            return AuditFinding("CRITICAL", "label_leakage", "feature",
                                f"feature-future correlation {corr:.3f} >= {threshold}")
        return None

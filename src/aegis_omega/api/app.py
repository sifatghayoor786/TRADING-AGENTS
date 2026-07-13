"""FastAPI command centre.

Read endpoints are open on localhost; every mutating control requires the
``X-Aegis-Admin-Token`` header matching AEGIS_API_ADMIN_TOKEN. LIVE mode
cannot be activated from the API at all — it requires environment-level
interlocks and a restart, by design.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

from ..platform_assembly import Platform

_DASHBOARD_PATH = Path(__file__).resolve().parents[3] / "dashboard" / "index.html"


def create_app(platform: Platform) -> FastAPI:
    app = FastAPI(title="AEGIS OMEGA SWARM", version="0.1.0",
                  description="Multi-agent MT5 trading platform command centre")

    def require_admin(x_aegis_admin_token: str = Header(default="")) -> None:
        expected = platform.settings.api_admin_token
        if not expected:
            raise HTTPException(403, "admin token not configured — controls disabled")
        if x_aegis_admin_token != expected:
            raise HTTPException(401, "invalid admin token")

    # ------------------------------------------------------------------ #
    # Read endpoints                                                      #
    # ------------------------------------------------------------------ #

    @app.get("/api/status")
    def status() -> dict:
        orch = platform.orchestrator.status()
        try:
            acct = platform.adapter.account()
            account = {
                "login": acct.login, "server": acct.server, "broker": acct.broker,
                "currency": acct.currency, "balance": acct.balance, "equity": acct.equity,
                "margin": acct.margin, "margin_free": acct.margin_free,
                "margin_level": acct.margin_level, "is_demo": acct.is_demo,
            }
        except Exception as exc:
            account = {"error": str(exc)}
        c = platform.risk.counters
        return {
            "state": orch.state.value,
            "mode": orch.mode.value,
            "profile": platform.profile.name.value,
            "account": account,
            "connection": platform.adapter.status().connected,
            "breaker": orch.breaker,
            "candidate_signals": orch.candidate_signals,
            "approved_signals": orch.approved_signals,
            "rejected_signals": orch.rejected_signals,
            "trades_today": c.trades_today,
            "daily_pnl": round(c.realized_pnl_today, 2),
            "weekly_pnl": round(c.realized_pnl_week, 2),
            "consecutive_losses": c.consecutive_losses,
            "quarantined_strategies": sorted(platform.risk.quarantined_strategies),
            "quarantined_symbols": sorted(platform.risk.quarantined_symbols),
            "workers": {s: vars(w) for s, w in orch.workers.items()},
        }

    @app.get("/api/agents")
    def agents() -> list[dict]:
        return platform.orchestrator.status().agents

    @app.get("/api/positions")
    def positions() -> list[dict]:
        return [vars(p) for p in platform.adapter.positions()]

    @app.get("/api/pending")
    def pending() -> list[dict]:
        return [vars(o) for o in platform.adapter.pending_orders()]

    @app.get("/api/decisions")
    def decisions(limit: int = 50) -> list[dict]:
        rows = platform.ledger.query(
            "SELECT ts, decision_id, action, symbol, strategy_id, risk_status, rejection_reason"
            " FROM decisions ORDER BY ts DESC LIMIT ?", (min(limit, 500),))
        return rows

    @app.get("/api/rejections")
    def rejections(limit: int = 200) -> dict:
        rows = platform.ledger.query(
            "SELECT rejection_reason, COUNT(*) AS n FROM decisions WHERE action='REJECT'"
            " GROUP BY rejection_reason ORDER BY n DESC LIMIT ?", (min(limit, 500),))
        return {"reasons": rows}

    @app.get("/api/performance")
    def performance(mode: str | None = None, dimension: str | None = None) -> dict:
        summary = platform.attribution.summary(mode=mode)
        out = {"summary": vars(summary), "execution": platform.attribution.execution_quality()}
        if dimension:
            out["breakdown"] = {k: vars(v) for k, v in
                                platform.attribution.breakdown(dimension, mode=mode).items()}
        return out

    @app.get("/api/regimes")
    def regimes() -> dict:
        out = {}
        for symbol, pipeline in platform.orchestrator.pipelines.items():
            view = pipeline.build_view(platform.clock.ts())
            if view is None:
                out[symbol] = {"status": "warming_up"}
                continue
            reg = view.regime.get(pipeline.execution_tf)
            out[symbol] = {
                "regime": reg.label.value if reg else "UNKNOWN",
                "confidence": reg.confidence if reg else 0,
                "session": view.session.session.value,
                "spread_points": view.liquidity.spread_points,
                "spread_percentile": view.liquidity.spread_percentile,
                "liquidity_veto": view.liquidity.veto,
            }
        return out

    @app.get("/api/audit")
    def audit(limit: int = 50) -> list[dict]:
        return platform.ledger.audit_warnings(limit=min(limit, 200))

    @app.get("/api/risk")
    def risk() -> dict:
        L = platform.risk.limits
        c = platform.risk.counters
        return {
            "limits": L.model_dump(),
            "breaker": vars(platform.risk.breaker),
            "trades_today": c.trades_today,
            "daily_pnl": round(c.realized_pnl_today, 2),
            "weekly_pnl": round(c.realized_pnl_week, 2),
            "consecutive_losses": c.consecutive_losses,
            "equity_peak": round(c.equity_peak, 2),
        }

    @app.get("/api/events")
    def events(symbol: str = "EURUSD") -> dict:
        st = platform.calendar.status(symbol)
        return {"symbol": symbol, "blocked": st.blocked, "reason": st.reason,
                "seconds_to_next_high_impact": st.seconds_to_next_high_impact,
                "provider_degraded": st.provider_degraded}

    # ------------------------------------------------------------------ #
    # Controls (admin token required)                                     #
    # ------------------------------------------------------------------ #

    @app.post("/api/control/start", dependencies=[Depends(require_admin)])
    async def start() -> dict:
        await platform.orchestrator.start()
        return {"state": platform.orchestrator.state.value}

    @app.post("/api/control/pause", dependencies=[Depends(require_admin)])
    def pause() -> dict:
        platform.orchestrator.pause()
        return {"state": platform.orchestrator.state.value}

    @app.post("/api/control/resume", dependencies=[Depends(require_admin)])
    def resume() -> dict:
        platform.orchestrator.resume()
        return {"state": platform.orchestrator.state.value}

    @app.post("/api/control/safe", dependencies=[Depends(require_admin)])
    def safe() -> dict:
        platform.orchestrator.enter_safe_mode("operator request")
        return {"state": platform.orchestrator.state.value}

    @app.post("/api/control/halt", dependencies=[Depends(require_admin)])
    async def halt(close_all: bool = False) -> dict:
        await platform.orchestrator.halt(close_all=close_all)
        return {"state": platform.orchestrator.state.value}

    @app.post("/api/control/close_all", dependencies=[Depends(require_admin)])
    def close_all(confirm: str = "") -> dict:
        if confirm != "CLOSE ALL POSITIONS":
            raise HTTPException(400, "pass confirm='CLOSE ALL POSITIONS' to execute")
        results = platform.execution.emergency_close_all(platform.clock.ts())
        return {"closed": sum(1 for r in results if r.accepted), "attempted": len(results)}

    @app.post("/api/control/disable_symbol", dependencies=[Depends(require_admin)])
    def disable_symbol(symbol: str) -> dict:
        platform.risk.quarantine_symbol(symbol, "operator disabled")
        return {"quarantined_symbols": sorted(platform.risk.quarantined_symbols)}

    @app.post("/api/control/disable_strategy", dependencies=[Depends(require_admin)])
    def disable_strategy(strategy_id: str) -> dict:
        platform.risk.quarantine_strategy(strategy_id, "operator disabled")
        return {"quarantined_strategies": sorted(platform.risk.quarantined_strategies)}

    @app.post("/api/control/quarantine_model", dependencies=[Depends(require_admin)])
    def quarantine_model(model_id: str, reason: str = "operator request") -> dict:
        platform.ledger.update_model_status(model_id, "QUARANTINED")
        platform.ledger.record_audit(platform.clock.ts(), "WARNING", "model_quarantine",
                                     model_id, reason, quarantine=True)
        return {"model_id": model_id, "status": "QUARANTINED"}

    @app.post("/api/control/reset_breaker", dependencies=[Depends(require_admin)])
    def reset_breaker(confirm: str = "") -> dict:
        if confirm != "RESET BREAKER":
            raise HTTPException(400, "pass confirm='RESET BREAKER' to execute")
        platform.risk.reset_breaker()
        return {"breaker": vars(platform.risk.breaker)}

    @app.post("/api/control/export_report", dependencies=[Depends(require_admin)])
    def export_report() -> dict:
        summary = platform.attribution.summary()
        by_strategy = {k: vars(v) for k, v in platform.attribution.breakdown("strategy_id").items()}
        path = Path("reports")
        path.mkdir(exist_ok=True)
        out = path / f"aegis-report-{int(platform.clock.ts())}.json"
        out.write_text(json.dumps({"summary": vars(summary), "by_strategy": by_strategy}, indent=2))
        return {"path": str(out)}

    @app.post("/api/control/live", dependencies=[Depends(require_admin)])
    def live_blocked() -> dict:
        raise HTTPException(
            403,
            "LIVE mode cannot be activated via the API. Set AEGIS_MODE=LIVE, "
            "AEGIS_ENABLE_LIVE=true and AEGIS_LIVE_CONFIRM_PHRASE in the environment "
            "and restart — see docs/OPERATIONS.md.",
        )

    # ------------------------------------------------------------------ #
    # Dashboard                                                           #
    # ------------------------------------------------------------------ #

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        if _DASHBOARD_PATH.exists():
            return _DASHBOARD_PATH.read_text()
        return "<h1>AEGIS OMEGA SWARM</h1><p>dashboard/index.html missing</p>"

    return app

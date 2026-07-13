"""Performance Attribution Agent.

Every number is computed from ledger trade rows — there is no code path
that can emit a performance figure without an identifiable dataset
behind it. Breakdowns by symbol, strategy, regime, session, timeframe,
direction, confidence band and mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.agent import AgentBase
from ..database.ledger import Ledger


@dataclass
class PerformanceSummary:
    n_trades: int = 0
    gross_pnl: float = 0.0
    net_pnl: float = 0.0
    commissions: float = 0.0
    swaps: float = 0.0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    expectancy: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    avg_holding_s: float = 0.0
    mae_mean_points: float = 0.0
    mfe_mean_points: float = 0.0
    dataset: str = ""


def _summary(rows: list[dict], dataset: str) -> PerformanceSummary:
    s = PerformanceSummary(dataset=dataset)
    if not rows:
        return s
    nets = np.array([r["gross_pnl"] - r["commission"] + r["swap"] for r in rows])
    s.n_trades = len(rows)
    s.gross_pnl = round(float(sum(r["gross_pnl"] for r in rows)), 2)
    s.commissions = round(float(sum(r["commission"] for r in rows)), 2)
    s.swaps = round(float(sum(r["swap"] for r in rows)), 2)
    s.net_pnl = round(float(nets.sum()), 2)
    wins = nets[nets > 0]
    losses = nets[nets <= 0]
    s.win_rate = round(len(wins) / len(nets), 4)
    s.avg_win = round(float(wins.mean()), 2) if len(wins) else 0.0
    s.avg_loss = round(float(losses.mean()), 2) if len(losses) else 0.0
    s.expectancy = round(float(nets.mean()), 4)
    gross_win = float(wins.sum())
    gross_loss = abs(float(losses.sum()))
    s.profit_factor = round(gross_win / gross_loss, 3) if gross_loss > 0 else float("inf") if gross_win > 0 else 0.0
    equity = np.cumsum(nets)
    peak = np.maximum.accumulate(equity)
    s.max_drawdown = round(float(np.max(peak - equity)), 2)
    s.avg_holding_s = round(float(np.mean([r["close_ts"] - r["open_ts"] for r in rows])), 1)
    s.mae_mean_points = round(float(np.mean([r["mae_points"] or 0 for r in rows])), 1)
    s.mfe_mean_points = round(float(np.mean([r["mfe_points"] or 0 for r in rows])), 1)
    return s


class AttributionAgent(AgentBase):
    kind = "reporting"
    name = "attribution"
    version = "1.1.0"
    purpose = "Ledger-derived performance accounting with dimensional breakdowns."

    def __init__(self, ledger: Ledger, **kw) -> None:
        super().__init__(**kw)
        self.ledger = ledger

    def summary(self, mode: str | None = None, run_label: str | None = None) -> PerformanceSummary:
        rows = self.ledger.trades(mode=mode, run_label=run_label)
        self.mark_success()
        return _summary(rows, dataset=f"mode={mode or 'ALL'} run={run_label or 'ALL'}")

    def breakdown(self, dimension: str, mode: str | None = None,
                  run_label: str | None = None) -> dict[str, PerformanceSummary]:
        """dimension in: symbol, strategy_id, regime, session, timeframe,
        direction, mode, confidence_band."""
        rows = self.ledger.trades(mode=mode, run_label=run_label)
        groups: dict[str, list[dict]] = {}
        for r in rows:
            if dimension == "confidence_band":
                c = r.get("confidence")
                key = "unknown" if c is None else f"{int(c * 10) / 10:.1f}"
            else:
                key = str(r.get(dimension) or "unknown")
            groups.setdefault(key, []).append(r)
        self.mark_success()
        return {k: _summary(v, dataset=f"{dimension}={k}") for k, v in sorted(groups.items())}

    def execution_quality(self, mode: str | None = None) -> dict:
        fills = self.ledger.query("SELECT slippage_points FROM fills")
        slippages = [f["slippage_points"] or 0.0 for f in fills]
        self.mark_success()
        return {
            "n_fills": len(slippages),
            "slippage_mean_points": round(float(np.mean(slippages)), 2) if slippages else 0.0,
            "slippage_p90_points": round(float(np.percentile(slippages, 90)), 2) if slippages else 0.0,
        }

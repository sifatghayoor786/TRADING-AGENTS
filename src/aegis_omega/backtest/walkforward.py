"""Walk-forward validation, Monte Carlo resampling and bootstrap
confidence intervals over ledger-recorded trades."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..database.ledger import Ledger
from ..messages.schemas import BarMsg
from .engine import BacktestConfig, BacktestEngine, BacktestResult


@dataclass
class WalkForwardWindow:
    index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    result: BacktestResult | None = None
    net_pnl: float = 0.0
    trades: int = 0


@dataclass
class WalkForwardReport:
    windows: list[WalkForwardWindow] = field(default_factory=list)
    total_net_pnl: float = 0.0
    total_trades: int = 0
    positive_windows: int = 0
    label: str = "WALK_FORWARD"


def walk_forward(
    bars_m1: list[BarMsg],
    base_config: BacktestConfig,
    n_windows: int = 4,
    train_frac_of_window: float = 0.7,
    ledger: Ledger | None = None,
) -> WalkForwardReport:
    """Rolling anchored walk-forward. Each window's training segment only
    warms up state (reliability statistics accumulate in a shared ledger);
    performance is measured strictly on the unseen test segment."""
    report = WalkForwardReport()
    n = len(bars_m1)
    window_len = n // n_windows
    shared_ledger = ledger or Ledger(":memory:")

    for k in range(n_windows):
        w_start = k * window_len
        w_end = n if k == n_windows - 1 else (k + 1) * window_len
        split = w_start + int((w_end - w_start) * train_frac_of_window)
        window = WalkForwardWindow(k, w_start, split, split, w_end)

        run_label = f"{base_config.run_label}-wf{k}"
        cfg = BacktestConfig(
            symbol=base_config.symbol, timeframes=base_config.timeframes,
            execution_tf=base_config.execution_tf, context_tf=base_config.context_tf,
            initial_balance=base_config.initial_balance, label="WALK_FORWARD",
            run_label=run_label, evaluation_stride_bars=base_config.evaluation_stride_bars,
            min_confidence=base_config.min_confidence, max_uncertainty=base_config.max_uncertainty,
            strategies=base_config.strategies, limits=base_config.limits, sim=base_config.sim,
            warmup_bars=max(split - w_start, base_config.warmup_bars),
        )
        engine = BacktestEngine(cfg, ledger=shared_ledger)
        # Feed train+test; warmup_bars covers the train segment so no orders
        # are placed until the test segment begins.
        window.result = engine.run(bars_m1[w_start:w_end])
        trades = shared_ledger.trades(run_label=run_label)
        window.trades = len(trades)
        window.net_pnl = sum(t["gross_pnl"] - t["commission"] + t["swap"] for t in trades)
        report.windows.append(window)
        report.total_net_pnl += window.net_pnl
        report.total_trades += window.trades
        if window.net_pnl > 0:
            report.positive_windows += 1
    return report


def monte_carlo_resample(trade_pnls: list[float], n_paths: int = 1000,
                         seed: int = 17) -> dict:
    """Bootstrap trade-order resampling: distribution of terminal P&L and
    max drawdown across resampled orderings."""
    if not trade_pnls:
        return {"n_trades": 0}
    rng = np.random.default_rng(seed)
    pnls = np.array(trade_pnls)
    terminals = np.empty(n_paths)
    max_dds = np.empty(n_paths)
    for i in range(n_paths):
        path = rng.choice(pnls, size=len(pnls), replace=True)
        equity = np.cumsum(path)
        peak = np.maximum.accumulate(equity)
        max_dds[i] = float(np.max(peak - equity))
        terminals[i] = float(equity[-1])
    return {
        "n_trades": len(pnls),
        "n_paths": n_paths,
        "terminal_p05": float(np.percentile(terminals, 5)),
        "terminal_p50": float(np.percentile(terminals, 50)),
        "terminal_p95": float(np.percentile(terminals, 95)),
        "max_dd_p50": float(np.percentile(max_dds, 50)),
        "max_dd_p95": float(np.percentile(max_dds, 95)),
        "prob_negative": float((terminals < 0).mean()),
    }


def bootstrap_ci(values: list[float], stat=np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 23) -> dict:
    if not values:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    arr = np.array(values)
    stats = np.array([stat(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)])
    return {
        "n": len(arr),
        "point": float(stat(arr)),
        "ci_low": float(np.percentile(stats, 100 * alpha / 2)),
        "ci_high": float(np.percentile(stats, 100 * (1 - alpha / 2))),
    }

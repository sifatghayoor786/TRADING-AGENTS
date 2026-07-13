"""Statistical Research Agent.

Distribution/conditional-return/event studies, transition probabilities,
signal decay, cost break-even, MAE/MFE and parameter-stability analysis.
Everything operates on identified datasets (bar arrays or the trade
ledger) — no metric is ever invented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.agent import AgentBase


@dataclass
class DistributionStudy:
    n: int
    mean: float
    std: float
    skew: float
    kurtosis: float
    quantiles: dict[str, float]


@dataclass
class ConditionalReturns:
    condition: str
    n: int
    horizons: dict[int, dict[str, float]]      # horizon -> {mean, std, hit_rate}


@dataclass
class BreakEvenStudy:
    cost_points: float
    mean_move_points: float
    breakeven_hit_rate: float
    viable: bool


class ResearchAgent(AgentBase):
    kind = "research"
    name = "statistics"
    version = "1.1.0"
    purpose = "Distribution, conditional-return, transition, decay, break-even and stability studies."

    # ------------------------------------------------------------------ #

    def distribution(self, returns: np.ndarray) -> DistributionStudy:
        r = np.asarray(returns, dtype=float)
        r = r[np.isfinite(r)]
        mu, sd = float(np.mean(r)), float(np.std(r))
        z = (r - mu) / sd if sd > 0 else r * 0
        self.mark_success()
        return DistributionStudy(
            n=len(r), mean=mu, std=sd,
            skew=float(np.mean(z ** 3)) if sd > 0 else 0.0,
            kurtosis=float(np.mean(z ** 4) - 3) if sd > 0 else 0.0,
            quantiles={q: float(np.quantile(r, float(q))) for q in ("0.01", "0.05", "0.25", "0.5", "0.75", "0.95", "0.99")},
        )

    def conditional_returns(self, close: np.ndarray, condition_mask: np.ndarray,
                            condition_name: str, horizons: tuple[int, ...] = (1, 5, 10, 20)) -> ConditionalReturns:
        """Forward returns following bars where the condition held. Forward
        windows that run past the end of data are excluded (no lookahead)."""
        close = np.asarray(close, dtype=float)
        idx = np.flatnonzero(condition_mask)
        result: dict[int, dict[str, float]] = {}
        for hz in horizons:
            valid = idx[idx + hz < len(close)]
            if len(valid) == 0:
                result[hz] = {"mean": 0.0, "std": 0.0, "hit_rate": 0.0, "n": 0}
                continue
            fwd = (close[valid + hz] - close[valid]) / close[valid]
            result[hz] = {"mean": float(np.mean(fwd)), "std": float(np.std(fwd)),
                          "hit_rate": float((fwd > 0).mean()), "n": len(valid)}
        self.mark_success()
        return ConditionalReturns(condition=condition_name, n=len(idx), horizons=result)

    def transition_matrix(self, labels: list[str]) -> dict[str, dict[str, float]]:
        """Empirical transition probabilities between regime labels."""
        counts: dict[str, dict[str, int]] = {}
        for a, b in zip(labels[:-1], labels[1:], strict=False):
            counts.setdefault(a, {}).setdefault(b, 0)
            counts[a][b] += 1
        out: dict[str, dict[str, float]] = {}
        for a, row in counts.items():
            total = sum(row.values())
            out[a] = {b: c / total for b, c in row.items()}
        self.mark_success()
        return out

    def signal_decay(self, close: np.ndarray, signal_idx: np.ndarray, direction: np.ndarray,
                     max_delay: int = 10, horizon: int = 10) -> dict[int, float]:
        """Mean directional forward return as a function of entry delay —
        quantifies how quickly a signal's edge erodes."""
        close = np.asarray(close, dtype=float)
        out: dict[int, float] = {}
        for delay in range(max_delay + 1):
            entries = signal_idx + delay
            valid = entries[entries + horizon < len(close)]
            dirs = direction[: len(valid)]
            if len(valid) == 0:
                out[delay] = 0.0
                continue
            fwd = (close[valid + horizon] - close[valid]) / close[valid]
            out[delay] = float(np.mean(fwd * dirs[: len(fwd)]))
        self.mark_success()
        return out

    def cost_breakeven(self, close: np.ndarray, point: float, cost_points: float,
                       horizon: int = 10) -> BreakEvenStudy:
        """Fraction of |forward moves| that exceed total cost — a hard floor
        on whether any strategy at this horizon can be net-positive."""
        close = np.asarray(close, dtype=float)
        if len(close) <= horizon:
            return BreakEvenStudy(cost_points, 0.0, 0.0, False)
        moves = np.abs(close[horizon:] - close[:-horizon]) / point
        hit = float((moves > cost_points).mean())
        self.mark_success()
        return BreakEvenStudy(
            cost_points=cost_points,
            mean_move_points=float(np.mean(moves)),
            breakeven_hit_rate=hit,
            viable=hit > 0.5,
        )

    def mae_mfe(self, trades: list[dict]) -> dict[str, float]:
        """MAE/MFE summary from ledger trade rows."""
        if not trades:
            return {"n": 0}
        mae = np.array([t.get("mae_points") or 0.0 for t in trades])
        mfe = np.array([t.get("mfe_points") or 0.0 for t in trades])
        self.mark_success()
        return {
            "n": len(trades),
            "mae_mean": float(np.mean(mae)), "mae_p90": float(np.percentile(mae, 10)),
            "mfe_mean": float(np.mean(mfe)), "mfe_p90": float(np.percentile(mfe, 90)),
        }

    def parameter_stability(self, evaluate, param_grid: list[float]) -> dict:
        """Run ``evaluate(param) -> metric`` over a grid; stable parameters
        show a plateau, fragile ones a spike. Returns grid, metrics and a
        plateau score (metric std of the best parameter's neighbourhood)."""
        metrics = [float(evaluate(p)) for p in param_grid]
        best_i = int(np.argmax(metrics))
        lo, hi = max(0, best_i - 1), min(len(metrics), best_i + 2)
        neighbourhood = metrics[lo:hi]
        self.mark_success()
        return {
            "grid": list(param_grid), "metrics": metrics,
            "best_param": param_grid[best_i], "best_metric": metrics[best_i],
            "plateau_std": float(np.std(neighbourhood)),
            "fragile": bool(np.std(neighbourhood) > 0.5 * abs(metrics[best_i]) + 1e-12),
        }

"""Leakage-safe model validation.

Chronological splits only; purged K-fold with embargo (samples whose
label horizon overlaps the test fold are dropped from training, plus an
embargo buffer after each test fold); calibration measurement; and a
mandatory naive-baseline comparison. No shuffled CV exists in this
codebase by design.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FoldResult:
    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    auc: float
    accuracy: float
    brier: float
    baseline_brier: float


@dataclass
class ValidationReport:
    folds: list[FoldResult] = field(default_factory=list)
    mean_auc: float = 0.0
    mean_brier: float = 0.0
    baseline_brier: float = 0.0
    beats_baseline: bool = False
    calibration_bins: list[tuple[float, float, int]] = field(default_factory=list)
    n_samples: int = 0
    label: str = "VALIDATION"


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def chronological_split(n: int, train_frac: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    cut = int(n * train_frac)
    return np.arange(cut), np.arange(cut, n)


def purged_kfold_indices(n: int, n_folds: int = 5, horizon: int = 10,
                         embargo: int = 20) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronologically-ordered folds. Training samples within ``horizon``
    bars before the test fold (label overlap) and ``embargo`` bars after it
    are purged."""
    folds = []
    fold_size = n // n_folds
    for k in range(n_folds):
        t0 = k * fold_size
        t1 = n if k == n_folds - 1 else (k + 1) * fold_size
        test = np.arange(t0, t1)
        train_mask = np.ones(n, dtype=bool)
        purge_start = max(0, t0 - horizon)
        purge_end = min(n, t1 + embargo)
        train_mask[purge_start:purge_end] = False
        folds.append((np.flatnonzero(train_mask), test))
    return folds


def calibration_curve(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[tuple[float, float, int]]:
    out = []
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.sum() == 0:
            continue
        out.append((float(p[mask].mean()), float(y[mask].mean()), int(mask.sum())))
    return out


def validate_model(model_factory, X: np.ndarray, y: np.ndarray,
                   n_folds: int = 5, horizon: int = 10, embargo: int = 20) -> ValidationReport:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    report = ValidationReport(n_samples=len(y))
    all_p, all_y = [], []
    for k, (train_idx, test_idx) in enumerate(purged_kfold_indices(len(y), n_folds, horizon, embargo)):
        if len(train_idx) < 50 or len(test_idx) < 10:
            continue
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        p = model.predict_proba(X[test_idx])
        yt = y[test_idx]
        base_rate = float(y[train_idx].mean())
        report.folds.append(FoldResult(
            fold=k, train_idx=train_idx, test_idx=test_idx,
            auc=auc_score(yt, p),
            accuracy=float(((p > 0.5) == yt).mean()),
            brier=brier(yt, p),
            baseline_brier=brier(yt, np.full_like(yt, base_rate)),
        ))
        all_p.append(p)
        all_y.append(yt)
    if report.folds:
        report.mean_auc = float(np.mean([f.auc for f in report.folds]))
        report.mean_brier = float(np.mean([f.brier for f in report.folds]))
        report.baseline_brier = float(np.mean([f.baseline_brier for f in report.folds]))
        report.beats_baseline = report.mean_brier < report.baseline_brier
        p_all = np.concatenate(all_p)
        y_all = np.concatenate(all_y)
        report.calibration_bins = calibration_curve(y_all, p_all)
    return report


def psi_drift(expected: np.ndarray, observed: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between a training feature distribution
    and live observations. > 0.25 conventionally signals material drift."""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    psi = 0.0
    for i in range(bins):
        e = ((expected > edges[i]) & (expected <= edges[i + 1])).mean()
        o = ((observed > edges[i]) & (observed <= edges[i + 1])).mean()
        e, o = max(e, 1e-6), max(o, 1e-6)
        psi += (o - e) * np.log(o / e)
    return float(psi)

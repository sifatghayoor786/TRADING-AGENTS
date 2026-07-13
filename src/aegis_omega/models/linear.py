"""Baseline models: regularized logistic regression and ridge regression,
implemented on numpy for full determinism and auditability. Heavier
model families (gradient-boosted trees, HMMs) plug into the same
``fit/predict_proba`` interface via the model registry."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LogisticModel:
    l2: float = 1.0
    lr: float = 0.1
    epochs: int = 500
    tol: float = 1e-7
    weights: np.ndarray | None = None
    bias: float = 0.0
    feature_means: np.ndarray | None = None
    feature_stds: np.ndarray | None = None
    converged: bool = False

    def _standardize(self, X: np.ndarray, fit: bool) -> np.ndarray:
        if fit:
            self.feature_means = X.mean(axis=0)
            self.feature_stds = np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
        return (X - self.feature_means) / self.feature_stds

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticModel":
        X = self._standardize(np.asarray(X, dtype=float), fit=True)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        w = np.zeros(d)
        b = 0.0
        prev_loss = np.inf
        for _ in range(self.epochs):
            z = X @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            grad_w = X.T @ (p - y) / n + self.l2 * w / n
            grad_b = float(np.mean(p - y))
            w -= self.lr * grad_w
            b -= self.lr * grad_b
            loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) \
                   + self.l2 * np.sum(w ** 2) / (2 * n)
            if abs(prev_loss - loss) < self.tol:
                self.converged = True
                break
            prev_loss = loss
        self.weights, self.bias = w, b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("model not fitted")
        X = self._standardize(np.asarray(X, dtype=float), fit=False)
        z = X @ self.weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def to_dict(self) -> dict:
        return {
            "kind": "logistic", "l2": self.l2,
            "weights": self.weights.tolist() if self.weights is not None else None,
            "bias": self.bias,
            "feature_means": self.feature_means.tolist() if self.feature_means is not None else None,
            "feature_stds": self.feature_stds.tolist() if self.feature_stds is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticModel":
        m = cls(l2=d.get("l2", 1.0))
        m.weights = np.array(d["weights"]) if d.get("weights") else None
        m.bias = d.get("bias", 0.0)
        m.feature_means = np.array(d["feature_means"]) if d.get("feature_means") else None
        m.feature_stds = np.array(d["feature_stds"]) if d.get("feature_stds") else None
        return m


@dataclass
class GradientBoostedStumps:
    """Gradient boosting with depth-1 trees on logistic loss — a real,
    non-linear learner that stays fully inspectable."""

    n_rounds: int = 100
    learning_rate: float = 0.1
    stumps: list[tuple[int, float, float, float]] = field(default_factory=list)
    base_score: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedStumps":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        pos = max(y.mean(), 1e-6)
        self.base_score = float(np.log(pos / max(1 - pos, 1e-6)))
        raw = np.full(n, self.base_score)
        self.stumps = []
        for _ in range(self.n_rounds):
            p = 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
            grad = y - p                      # negative gradient of logloss
            best = None
            for j in range(d):
                order = np.argsort(X[:, j])
                xs = X[order, j]
                gs = grad[order]
                csum = np.cumsum(gs)
                total = csum[-1]
                # candidate splits between distinct values (subsample for speed)
                idxs = np.arange(9, n - 10, max(1, n // 32))
                for i in idxs:
                    if xs[i] == xs[i + 1]:
                        continue
                    left_n, right_n = i + 1, n - i - 1
                    left_mean = csum[i] / left_n
                    right_mean = (total - csum[i]) / right_n
                    gain = left_n * left_mean ** 2 + right_n * right_mean ** 2
                    if best is None or gain > best[0]:
                        thresh = (xs[i] + xs[i + 1]) / 2
                        best = (gain, j, thresh, left_mean, right_mean)
            if best is None:
                break
            _, j, thresh, lv, rv = best
            self.stumps.append((j, thresh, lv * self.learning_rate * 4.0,
                                rv * self.learning_rate * 4.0))
            raw = raw + np.where(X[:, j] <= thresh, self.stumps[-1][2], self.stumps[-1][3])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        raw = np.full(len(X), self.base_score)
        for j, thresh, lv, rv in self.stumps:
            raw = raw + np.where(X[:, j] <= thresh, lv, rv)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))

    def to_dict(self) -> dict:
        return {"kind": "gb_stumps", "base_score": self.base_score,
                "stumps": [list(s) for s in self.stumps]}

    @classmethod
    def from_dict(cls, d: dict) -> "GradientBoostedStumps":
        m = cls()
        m.base_score = d["base_score"]
        m.stumps = [tuple(s) for s in d["stumps"]]
        return m

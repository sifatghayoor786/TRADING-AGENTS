"""Model registry with champion-challenger lifecycle, rollback and drift
detection. All state persists in the ledger's ``models`` table."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..core.agent import AgentBase
from ..core.ids import new_uuid
from ..database.ledger import Ledger
from .linear import GradientBoostedStumps, LogisticModel
from .validation import ValidationReport, psi_drift, validate_model

_MODEL_KINDS = {"logistic": LogisticModel, "gb_stumps": GradientBoostedStumps}


@dataclass
class RegisteredModel:
    model_id: str
    kind: str
    feature_version: str
    status: str          # CHALLENGER | CHAMPION | QUARANTINED | RETIRED
    metrics: dict
    model: object


class ModelRegistry(AgentBase):
    kind = "models"
    name = "registry"
    version = "1.1.0"
    purpose = "Champion-challenger model lifecycle with validation gates, drift detection and rollback."

    def __init__(self, ledger: Ledger, min_auc: float = 0.53,
                 drift_psi_threshold: float = 0.25, **kw) -> None:
        super().__init__(**kw)
        self.ledger = ledger
        self.min_auc = min_auc
        self.drift_psi_threshold = drift_psi_threshold
        self._train_feature_snapshot: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ #

    def train_and_register(self, kind: str, X: np.ndarray, y: np.ndarray,
                           feature_version: str, ts: float,
                           horizon: int = 10, embargo: int = 20) -> tuple[RegisteredModel | None, ValidationReport]:
        """Train, validate with purged CV + embargo, and register only if the
        model beats the naive baseline AND clears the AUC floor."""
        factory = _MODEL_KINDS[kind]
        report = validate_model(factory, X, y, horizon=horizon, embargo=embargo)

        if not report.folds or not report.beats_baseline or report.mean_auc < self.min_auc:
            self.ledger.record_event("model_rejected", self.agent_id, {
                "kind": kind, "feature_version": feature_version,
                "mean_auc": report.mean_auc, "beats_baseline": report.beats_baseline,
            }, ts)
            return None, report

        model = factory()
        model.fit(X, y)          # final fit on all data after validation passed
        model_id = f"{kind}-{feature_version}-{new_uuid()[:8]}"
        metrics = {
            "mean_auc": round(report.mean_auc, 4),
            "mean_brier": round(report.mean_brier, 4),
            "baseline_brier": round(report.baseline_brier, 4),
            "n_samples": report.n_samples,
            "label": report.label,
        }
        self.ledger.record_model(ts, model_id, kind, feature_version, "CHALLENGER",
                                 metrics, model.to_dict())
        self._train_feature_snapshot[model_id] = X[:, 0].copy()   # drift reference (first feature)
        self.mark_success()
        return RegisteredModel(model_id, kind, feature_version, "CHALLENGER", metrics, model), report

    def promote(self, model_id: str, ts: float) -> None:
        """Challenger becomes champion; previous champion is retired (kept
        for rollback)."""
        rows = self.ledger.query("SELECT model_id FROM models WHERE status='CHAMPION'")
        for r in rows:
            self.ledger.update_model_status(r["model_id"], "RETIRED")
        self.ledger.update_model_status(model_id, "CHAMPION")
        self.ledger.record_event("model_promoted", self.agent_id, {"model_id": model_id}, ts)

    def rollback(self, ts: float) -> str | None:
        """Re-promote the most recently retired champion."""
        rows = self.ledger.query(
            "SELECT model_id FROM models WHERE status='RETIRED' ORDER BY ts DESC LIMIT 1")
        if not rows:
            return None
        current = self.ledger.query("SELECT model_id FROM models WHERE status='CHAMPION'")
        for r in current:
            self.ledger.update_model_status(r["model_id"], "QUARANTINED")
        self.ledger.update_model_status(rows[0]["model_id"], "CHAMPION")
        self.ledger.record_event("model_rollback", self.agent_id, {"model_id": rows[0]["model_id"]}, ts)
        return rows[0]["model_id"]

    def quarantine(self, model_id: str, reason: str, ts: float) -> None:
        self.ledger.update_model_status(model_id, "QUARANTINED")
        self.ledger.record_audit(ts, "WARNING", "model_quarantine", model_id, reason, quarantine=True)

    def champion(self) -> RegisteredModel | None:
        rows = self.ledger.query("SELECT * FROM models WHERE status='CHAMPION' ORDER BY ts DESC LIMIT 1")
        if not rows:
            return None
        r = rows[0]
        payload = json.loads(r["payload"])
        model = _MODEL_KINDS[r["kind"]].from_dict(payload)
        return RegisteredModel(r["model_id"], r["kind"], r["feature_version"],
                               r["status"], json.loads(r["metrics"]), model)

    def check_drift(self, model_id: str, live_feature: np.ndarray, ts: float) -> float | None:
        ref = self._train_feature_snapshot.get(model_id)
        if ref is None or len(live_feature) < 50:
            return None
        psi = psi_drift(ref, live_feature)
        if psi > self.drift_psi_threshold:
            self.quarantine(model_id, f"feature drift PSI={psi:.3f}", ts)
        return psi

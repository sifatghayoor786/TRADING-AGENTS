"""Regime Intelligence Agent.

Probabilistic classification built on transparent statistical features:
directional efficiency, ATR ratios, range compression, swing structure
and spread state. Scores are computed per regime, passed through a
softmax, and the argmax label is emitted with the full distribution.
ML models can later re-rank these probabilities via the model registry;
the statistical layer always remains as the auditable baseline.
"""

from __future__ import annotations

import math
import time

import numpy as np

from ..core.agent import AgentBase
from ..features.anatomy import AnatomySnapshot
from ..messages.schemas import AgentEnvelope, RegimeLabel, RegimeReport
from ..structure.swings import StructureState


def _softmax(scores: dict[RegimeLabel, float], temperature: float = 1.0) -> dict[RegimeLabel, float]:
    mx = max(scores.values())
    exps = {k: math.exp((v - mx) / temperature) for k, v in scores.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}


class RegimeClassifier(AgentBase):
    kind = "regimes"
    name = "intelligence"
    version = "1.2.0"
    purpose = "Probabilistic market regime classification from transparent statistical features."

    def __init__(self, min_bars: int = 60, **kw) -> None:
        super().__init__(**kw)
        self.min_bars = min_bars

    def classify(
        self,
        symbol: str,
        timeframe: str,
        anatomy: AnatomySnapshot,
        structure: StructureState,
        spread_percentile: float = 50.0,
        seconds_since_news: float | None = None,
        tick_rate_per_s: float | None = None,
    ) -> RegimeReport:
        t0 = time.monotonic()
        n = anatomy.n

        if n < self.min_bars:
            return self._report(symbol, timeframe, {RegimeLabel.UNKNOWN: 1.0}, {}, t0)

        eff = float(np.mean(anatomy.directional_efficiency[-10:]))
        atr_now = float(anatomy.atr[-1])
        atr_prev = float(np.mean(anatomy.atr[-30:-10])) if n >= 30 else atr_now
        atr_ratio = atr_now / atr_prev if atr_prev > 0 else 1.0
        compression = float(np.mean(anatomy.compression_score[-8:]))
        expansion = float(anatomy.expansion_score[-1])
        rng_pct = float(anatomy.range_percentile[-1])
        overlap = float(np.mean(anatomy.overlap[-8:]))
        trend_dir = structure.trend_direction
        maturity = structure.trend_maturity
        pullback_orderliness = float(np.mean(anatomy.body_to_range[-5:]))

        features = {
            "efficiency_10": round(eff, 4),
            "atr_ratio": round(atr_ratio, 4),
            "compression_8": round(compression, 4),
            "expansion_last": round(expansion, 4),
            "range_percentile": round(rng_pct, 2),
            "overlap_8": round(overlap, 4),
            "trend_direction": float(trend_dir),
            "trend_maturity": round(maturity, 3),
            "spread_percentile": round(spread_percentile, 2),
        }

        s: dict[RegimeLabel, float] = {label: 0.0 for label in RegimeLabel}
        s[RegimeLabel.STRONG_TREND] = 3.0 * eff + (1.5 if abs(trend_dir) == 1 else -1.0) - 1.2 * overlap
        s[RegimeLabel.WEAK_TREND] = 1.5 * eff + (0.8 if abs(trend_dir) == 1 else -0.8) - 0.2
        s[RegimeLabel.ORDERLY_PULLBACK_TREND] = (
            1.2 * eff + (1.2 if abs(trend_dir) == 1 else -1.0) + 1.0 * pullback_orderliness - 0.5 * maturity
        )
        s[RegimeLabel.RANGE] = 2.0 * overlap - 2.0 * eff + (0.8 if trend_dir == 0 else -0.4)
        s[RegimeLabel.COMPRESSED_RANGE] = 2.5 * compression + 1.2 * overlap - 2.0 * eff - 0.3
        s[RegimeLabel.VOLATILITY_EXPANSION] = 1.8 * (atr_ratio - 1.0) + 0.8 * max(expansion, 0.0) - 0.3
        s[RegimeLabel.BREAKOUT_TRANSITION] = (
            1.5 * max(expansion, 0.0) + 1.0 * compression + (0.6 if rng_pct > 80 else -0.4) - 0.4
        )
        s[RegimeLabel.REVERSAL_TRANSITION] = (1.8 if structure.choch else -1.2) + 0.6 * maturity
        s[RegimeLabel.POST_NEWS_INSTABILITY] = -3.0
        if seconds_since_news is not None and seconds_since_news < 1800:
            s[RegimeLabel.POST_NEWS_INSTABILITY] = 2.5 - seconds_since_news / 1800.0 + max(expansion, 0.0)
        s[RegimeLabel.ILLIQUID] = -3.0
        if tick_rate_per_s is not None and tick_rate_per_s < 0.2:
            s[RegimeLabel.ILLIQUID] = 2.0 - 5.0 * tick_rate_per_s
        s[RegimeLabel.SPREAD_DISTORTED] = (spread_percentile - 90.0) / 5.0
        s[RegimeLabel.ABNORMAL] = 1.5 * max(atr_ratio - 3.0, 0.0) - 1.5
        s[RegimeLabel.UNKNOWN] = -2.0

        probs = _softmax(s, temperature=1.2)
        return self._report(symbol, timeframe, probs, features, t0)

    def _report(self, symbol: str, timeframe: str, probs: dict[RegimeLabel, float],
                features: dict[str, float], t0: float) -> RegimeReport:
        label = max(probs, key=lambda k: probs[k])
        confidence = probs[label]
        latency = self.observe_latency(t0)
        self.mark_success()
        # normalize exactly to 1.0 for schema validation
        total = sum(probs.values())
        probs_norm = {k.value: v / total for k, v in probs.items()}
        return RegimeReport(
            envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                   ts_utc=self.clock.ts(), latency_ms=latency),
            symbol=symbol, timeframe=timeframe, label=label,
            probabilities=probs_norm, confidence=round(confidence, 4), features=features,
        )

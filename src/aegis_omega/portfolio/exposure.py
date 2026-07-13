"""Correlation and Exposure Agent.

Aggregates open positions into signed currency exposures (risk-percent
units), computes rolling pair correlations from returns, and clusters
symbols whose correlation exceeds a threshold — so ten correlated trades
are recognized as one concentrated bet, not ten independent risks.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from ..broker.base import BrokerPosition
from ..broker.symbols import split_currencies
from ..core.agent import AgentBase
from ..messages.schemas import AgentEnvelope, ExposureReport


class ExposureAgent(AgentBase):
    kind = "portfolio"
    name = "exposure"
    version = "1.1.0"
    purpose = "Currency/correlation exposure aggregation and concentrated-risk clustering."

    def __init__(self, correlation_threshold: float = 0.7, returns_window: int = 200, **kw) -> None:
        super().__init__(**kw)
        self.correlation_threshold = correlation_threshold
        self.returns_window = returns_window
        self._closes: dict[str, deque] = {}

    def on_close_price(self, symbol: str, close: float) -> None:
        self._closes.setdefault(symbol, deque(maxlen=self.returns_window + 1)).append(close)

    # ------------------------------------------------------------------ #

    def correlation_matrix(self, symbols: list[str]) -> tuple[list[str], np.ndarray]:
        usable = [s for s in symbols if len(self._closes.get(s, ())) >= 30]
        if len(usable) < 2:
            return usable, np.eye(len(usable))
        min_len = min(len(self._closes[s]) for s in usable)
        rets = []
        for s in usable:
            closes = np.array(list(self._closes[s])[-min_len:])
            rets.append(np.diff(np.log(closes)))
        R = np.corrcoef(np.vstack(rets))
        return usable, np.nan_to_num(R, nan=0.0)

    def clusters(self, symbols: list[str]) -> list[list[str]]:
        """Union-find over |corr| >= threshold."""
        usable, R = self.correlation_matrix(symbols)
        n = len(usable)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(n):
            for j in range(i + 1, n):
                if abs(R[i, j]) >= self.correlation_threshold:
                    parent[find(i)] = find(j)
        groups: dict[int, list[str]] = {}
        for i, s in enumerate(usable):
            groups.setdefault(find(i), []).append(s)
        return [sorted(g) for g in groups.values() if len(g) >= 2]

    # ------------------------------------------------------------------ #

    def report(
        self,
        positions: list[BrokerPosition],
        risk_amount_by_position: dict[str, float],
        equity: float,
    ) -> ExposureReport:
        """``risk_amount_by_position`` carries account-currency stop-risk
        amounts; they are converted to percent-of-equity here so every
        exposure figure downstream is in consistent risk-percent units."""
        t0 = time.monotonic()
        currency: dict[str, float] = {}
        gross = 0.0
        net_signed = 0.0

        for p in positions:
            amount = risk_amount_by_position.get(p.position_id, 0.0)
            risk = (amount / equity * 100.0) if equity > 0 else 0.0
            sign = 1.0 if p.direction == "LONG" else -1.0
            base, quote = split_currencies(p.symbol)
            if base:
                currency[base] = currency.get(base, 0.0) + sign * risk
            if quote:
                currency[quote] = currency.get(quote, 0.0) - sign * risk
            gross += abs(risk)
            net_signed += sign * risk

        open_symbols = sorted({p.symbol for p in positions})
        clusters = self.clusters(open_symbols) if len(open_symbols) >= 2 else []
        usable, R = self.correlation_matrix(open_symbols)
        max_corr = 0.0
        if len(usable) >= 2:
            off = R[~np.eye(len(usable), dtype=bool)]
            if off.size:
                max_corr = float(np.max(np.abs(off)))

        latency = self.observe_latency(t0)
        self.mark_success()
        return ExposureReport(
            envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                   ts_utc=self.clock.ts(), latency_ms=latency),
            currency_exposure={k: round(v, 4) for k, v in currency.items()},
            gross_exposure_pct=round(gross, 4),
            net_exposure_pct=round(net_signed, 4),
            portfolio_heat_pct=round(gross, 4),
            open_positions=len(positions),
            correlated_clusters=clusters,
            max_pair_correlation=round(max_corr, 4),
        )

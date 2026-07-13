"""Liquidity and Execution-Quality Agent.

Tracks per-symbol spread distribution, tick arrival rate, quote
instability, realized slippage and broker rejection rate. Produces a
LiquidityReport and can VETO trades outright when execution conditions
are unacceptable.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core.agent import AgentBase
from ..messages.schemas import AgentEnvelope, LiquidityReport, TickMsg


@dataclass
class _SymbolLiquidity:
    spreads: deque = field(default_factory=lambda: deque(maxlen=2000))
    tick_times: deque = field(default_factory=lambda: deque(maxlen=600))
    mids: deque = field(default_factory=lambda: deque(maxlen=120))
    slippage_samples: deque = field(default_factory=lambda: deque(maxlen=200))
    submissions: int = 0
    rejections: int = 0
    latency_samples: deque = field(default_factory=lambda: deque(maxlen=200))


class LiquidityAgent(AgentBase):
    kind = "liquidity"
    name = "execution_quality"
    version = "1.1.0"
    purpose = "Estimate spread/slippage/rejection risk; veto trades in bad execution conditions."

    def __init__(self, max_spread_percentile: float = 80.0,
                 max_slippage_points: float = 25.0,
                 max_rejection_probability: float = 0.2,
                 min_tick_rate_per_s: float = 0.05,
                 tick_rate_meaningful: bool = True, **kw) -> None:
        super().__init__(**kw)
        self.max_spread_percentile = max_spread_percentile
        self.max_slippage_points = max_slippage_points
        self.max_rejection_probability = max_rejection_probability
        self.min_tick_rate_per_s = min_tick_rate_per_s
        # Bar-replay backtests synthesize ticks from bars, so tick arrival
        # rate is an artifact there — the engine disables this check.
        self.tick_rate_meaningful = tick_rate_meaningful
        self._by_symbol: dict[str, _SymbolLiquidity] = {}

    def _sym(self, symbol: str) -> _SymbolLiquidity:
        return self._by_symbol.setdefault(symbol, _SymbolLiquidity())

    # ---- observations -------------------------------------------------------

    def on_tick(self, tick: TickMsg, point: float) -> None:
        s = self._sym(tick.symbol)
        s.spreads.append((tick.ask - tick.bid) / point)
        s.tick_times.append(tick.ts_utc)
        s.mids.append(tick.mid)

    def on_execution(self, symbol: str, accepted: bool, slippage_points: float = 0.0,
                     latency_ms: float = 0.0) -> None:
        s = self._sym(symbol)
        s.submissions += 1
        if not accepted:
            s.rejections += 1
        else:
            s.slippage_samples.append(slippage_points)
        if latency_ms > 0:
            s.latency_samples.append(latency_ms)

    # ---- assessment ---------------------------------------------------------

    def assess(self, symbol: str, current_spread_points: float,
               max_acceptable_spread_points: float | None = None,
               profile_max_spread_percentile: float | None = None) -> LiquidityReport:
        t0 = time.monotonic()
        s = self._sym(symbol)

        spreads = np.array(s.spreads) if s.spreads else np.array([current_spread_points])
        # Mid-rank percentile: ties count half, so a constant spread sits at
        # the 50th percentile instead of degenerating to the 100th. Ties are
        # tolerance-based — point conversions introduce float noise.
        tol = max(1e-9, 0.02 * abs(current_spread_points))
        below = float((spreads < current_spread_points - tol).mean())
        ties = float((np.abs(spreads - current_spread_points) <= tol).mean())
        pct = (below + 0.5 * ties) * 100.0
        recent = spreads[-20:]
        accelerating = len(recent) >= 10 and float(np.mean(recent[-5:])) > 1.5 * float(np.mean(recent[:5]))

        tick_rate = 0.0
        if len(s.tick_times) >= 2:
            span = s.tick_times[-1] - s.tick_times[0]
            tick_rate = (len(s.tick_times) - 1) / span if span > 0 else 0.0

        instability = 0.0
        if len(s.mids) >= 10:
            mids = np.array(s.mids)
            rets = np.diff(mids) / mids[:-1]
            instability = float(np.std(rets) * 1e4)   # bp volatility of quotes

        slip = float(np.mean(s.slippage_samples)) if s.slippage_samples else 1.0
        slip_p90 = float(np.percentile(np.array(s.slippage_samples), 90)) if len(s.slippage_samples) >= 10 else slip * 2
        rej_prob = (s.rejections / s.submissions) if s.submissions >= 5 else 0.0
        latency = float(np.mean(s.latency_samples)) if s.latency_samples else 0.0

        veto = False
        reason = ""
        limit_pct = profile_max_spread_percentile if profile_max_spread_percentile is not None else self.max_spread_percentile
        if max_acceptable_spread_points is not None and current_spread_points > max_acceptable_spread_points:
            veto, reason = True, f"spread {current_spread_points:.1f}pts exceeds strategy limit {max_acceptable_spread_points:.1f}"
        elif pct > limit_pct and len(spreads) >= 50:
            veto, reason = True, f"spread at percentile {pct:.0f} > {limit_pct:.0f}"
        elif accelerating:
            veto, reason = True, "spread accelerating"
        elif slip_p90 > self.max_slippage_points:
            veto, reason = True, f"p90 slippage {slip_p90:.1f}pts > {self.max_slippage_points}"
        elif rej_prob > self.max_rejection_probability:
            veto, reason = True, f"rejection probability {rej_prob:.2f}"
        elif (self.tick_rate_meaningful and len(s.tick_times) >= 10
              and tick_rate < self.min_tick_rate_per_s):
            veto, reason = True, f"tick rate {tick_rate:.3f}/s — illiquid"

        lat = self.observe_latency(t0)
        self.mark_success()
        return LiquidityReport(
            envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                   ts_utc=self.clock.ts(), latency_ms=lat),
            symbol=symbol, spread_points=current_spread_points, spread_percentile=pct,
            spread_accelerating=accelerating, tick_rate_per_s=round(tick_rate, 3),
            quote_instability=round(instability, 4),
            slippage_risk_points=round(slip_p90, 2),
            rejection_probability=round(min(rej_prob, 1.0), 4),
            latency_ms=round(latency, 2), veto=veto, veto_reason=reason,
        )

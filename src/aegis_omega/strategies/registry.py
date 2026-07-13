"""Strategy swarm registry: instantiates the 18 specialist agents."""

from __future__ import annotations

from ..core.clock import Clock
from .base import StrategyAgent
from .breakout import (
    BreakoutAcceptanceAgent,
    FailedBreakoutAgent,
    SessionOpeningAgent,
    VolatilityCompressionAgent,
)
from .meanrev import (
    LiquiditySweepReclaimAgent,
    RangeRotationAgent,
    StatisticalMeanReversionAgent,
    StructureReversalAgent,
)
from .specialists import (
    AdaptiveExitSpecialist,
    CostAwareMicroScalper,
    IntradayGoldSpecialist,
    JPYCrossSpecialist,
    MajorFXScalpingAgent,
)
from .trend import (
    DeepPullbackAgent,
    MomentumExpansionAgent,
    MTFContinuationAgent,
    ShallowPullbackScalper,
    TrendContinuationAgent,
)

ALL_STRATEGY_CLASSES: list[type[StrategyAgent]] = [
    TrendContinuationAgent,            # 1
    DeepPullbackAgent,                 # 2
    ShallowPullbackScalper,            # 3
    BreakoutAcceptanceAgent,           # 4
    FailedBreakoutAgent,               # 5
    LiquiditySweepReclaimAgent,        # 6
    RangeRotationAgent,                # 7
    StatisticalMeanReversionAgent,     # 8
    MomentumExpansionAgent,            # 9
    SessionOpeningAgent,               # 10
    VolatilityCompressionAgent,        # 11
    StructureReversalAgent,            # 12
    MTFContinuationAgent,              # 13
    IntradayGoldSpecialist,            # 14
    MajorFXScalpingAgent,              # 15
    JPYCrossSpecialist,                # 16
    CostAwareMicroScalper,             # 17
    AdaptiveExitSpecialist,            # 18 (exit adviser)
]


def build_swarm(enabled: list[str] | None = None, clock: Clock | None = None) -> list[StrategyAgent]:
    """Instantiate the swarm. ``enabled`` filters by short name (e.g.
    'trend_continuation'); None enables everything."""
    swarm: list[StrategyAgent] = []
    for cls in ALL_STRATEGY_CLASSES:
        if enabled is not None and cls.name not in enabled:
            continue
        swarm.append(cls(clock=clock))
    return swarm


def entry_strategies(swarm: list[StrategyAgent]) -> list[StrategyAgent]:
    return [s for s in swarm if s.name != "adaptive_exit"]

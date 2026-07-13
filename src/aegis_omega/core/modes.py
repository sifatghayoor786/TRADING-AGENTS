"""Execution modes, operating profiles and system states."""

from __future__ import annotations

from enum import Enum


class Mode(str, Enum):
    """Platform execution mode. PAPER is the default; LIVE is interlocked."""

    RESEARCH = "RESEARCH"
    BACKTEST = "BACKTEST"
    PAPER = "PAPER"
    DEMO = "DEMO"
    SHADOW = "SHADOW"
    LIVE = "LIVE"
    SAFE = "SAFE"
    HALTED = "HALTED"

    @property
    def places_broker_orders(self) -> bool:
        """Only DEMO and LIVE send orders to a real broker terminal."""
        return self in (Mode.DEMO, Mode.LIVE)

    @property
    def evaluates_signals(self) -> bool:
        return self not in (Mode.SAFE, Mode.HALTED)


class Profile(str, Enum):
    CONSERVATIVE = "CONSERVATIVE"
    BALANCED = "BALANCED"
    ACTIVE = "ACTIVE"
    HIGH_THROUGHPUT_RESEARCH = "HIGH_THROUGHPUT_RESEARCH"


#: Modes in which the HIGH_THROUGHPUT_RESEARCH profile is permitted.
HIGH_THROUGHPUT_ALLOWED_MODES = frozenset(
    {Mode.RESEARCH, Mode.BACKTEST, Mode.PAPER, Mode.DEMO}
)


class AgentHealth(str, Enum):
    STARTING = "STARTING"
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"
    STOPPED = "STOPPED"


class SystemState(str, Enum):
    BOOTING = "BOOTING"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    SAFE = "SAFE"
    HALTED = "HALTED"

"""Agent base class: identity, versioning, heartbeats, health and latency."""

from __future__ import annotations

import time

# AgentBase is a concrete base: shared identity/health/latency behaviour.
from collections import deque
from typing import Any

from .clock import Clock
from .modes import AgentHealth


class AgentBase:
    """Common contract for every specialist agent in the swarm.

    Subclasses expose a unique ``agent_id``, a semantic ``version`` and a
    one-line ``purpose``. The orchestrator tracks health via heartbeats and
    per-call latency samples recorded by :meth:`observe_latency`.
    """

    kind: str = "agent"
    name: str = "base"
    version: str = "1.0.0"
    purpose: str = ""

    def __init__(self, clock: Clock | None = None) -> None:
        self.clock = clock or Clock()
        self.health: AgentHealth = AgentHealth.STARTING
        self._last_heartbeat: float = self.clock.monotonic()
        self._latencies_ms: deque[float] = deque(maxlen=256)
        self._error_count = 0
        self._call_count = 0

    # ---- identity ----------------------------------------------------------

    @property
    def agent_id(self) -> str:
        return f"{self.kind}.{self.name}"

    # ---- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self.health = AgentHealth.HEALTHY
        self.heartbeat()

    def stop(self) -> None:
        self.health = AgentHealth.STOPPED

    def heartbeat(self) -> None:
        self._last_heartbeat = self.clock.monotonic()

    def seconds_since_heartbeat(self) -> float:
        return self.clock.monotonic() - self._last_heartbeat

    def mark_error(self, degrade_after: int = 3, fail_after: int = 10) -> None:
        self._error_count += 1
        if self._error_count >= fail_after:
            self.health = AgentHealth.FAILED
        elif self._error_count >= degrade_after:
            self.health = AgentHealth.DEGRADED

    def mark_success(self) -> None:
        self._call_count += 1
        if self.health == AgentHealth.DEGRADED and self._error_count > 0:
            self._error_count -= 1
            if self._error_count == 0:
                self.health = AgentHealth.HEALTHY
        self.heartbeat()

    # ---- latency -----------------------------------------------------------

    def observe_latency(self, started_monotonic: float) -> float:
        ms = (time.monotonic() - started_monotonic) * 1000.0
        self._latencies_ms.append(ms)
        return ms

    @property
    def latency_p50_ms(self) -> float:
        if not self._latencies_ms:
            return 0.0
        s = sorted(self._latencies_ms)
        return s[len(s) // 2]

    # ---- introspection -----------------------------------------------------

    def describe(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "version": self.version,
            "purpose": self.purpose,
            "health": self.health.value,
            "calls": self._call_count,
            "errors": self._error_count,
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "seconds_since_heartbeat": round(self.seconds_since_heartbeat(), 3),
        }

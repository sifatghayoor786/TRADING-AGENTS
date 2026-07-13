"""Economic Event Agent — provider-agnostic calendar interface.

Events are never fabricated: the agent only serves events loaded from a
real provider (file export, API adapter). When the provider is stale or
unavailable, the agent reports degraded status and the platform behaves
conservatively (configurable fail-closed blocking for high-impact
currencies is off by default but recommended for LIVE).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..broker.symbols import split_currencies
from ..core.agent import AgentBase


@dataclass(frozen=True)
class EconomicEvent:
    event_id: str
    ts_utc: float
    currency: str            # e.g. "USD"
    title: str
    impact: str              # HIGH | MEDIUM | LOW
    source: str


class CalendarProvider(Protocol):
    def fetch(self) -> list[EconomicEvent]: ...
    def name(self) -> str: ...


class FileCalendarProvider:
    """Load events from a JSON file (list of {event_id, ts_utc, currency,
    title, impact}). Suitable for broker/ForexFactory exports."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def name(self) -> str:
        return f"file:{self.path}"

    def fetch(self) -> list[EconomicEvent]:
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text())
        events = []
        for row in data:
            events.append(EconomicEvent(
                event_id=str(row["event_id"]), ts_utc=float(row["ts_utc"]),
                currency=str(row["currency"]).upper(), title=str(row.get("title", "")),
                impact=str(row.get("impact", "MEDIUM")).upper(), source=self.name(),
            ))
        return events


@dataclass
class EventWindowStatus:
    blocked: bool
    reason: str = ""
    seconds_to_next_high_impact: float | None = None
    seconds_since_last_high_impact: float | None = None
    provider_degraded: bool = False


class EconomicEventAgent(AgentBase):
    kind = "events"
    name = "calendar"
    version = "1.1.0"
    purpose = "Pre/post high-impact event blocking with provider-outage awareness."

    def __init__(self, provider: CalendarProvider | None = None,
                 block_before_s: float = 20 * 60, block_after_s: float = 15 * 60,
                 cache_ttl_s: float = 6 * 3600, stale_after_s: float = 48 * 3600,
                 fail_closed: bool = False, **kw) -> None:
        super().__init__(**kw)
        self.provider = provider
        self.block_before_s = block_before_s
        self.block_after_s = block_after_s
        self.cache_ttl_s = cache_ttl_s
        self.stale_after_s = stale_after_s
        self.fail_closed = fail_closed
        self._cache: list[EconomicEvent] = []
        self._cache_ts: float = 0.0
        self._degraded = False

    def refresh(self, now: float | None = None) -> None:
        now = now if now is not None else self.clock.ts()
        if self.provider is None:
            self._degraded = True
            return
        try:
            events = self.provider.fetch()
            self._cache = sorted(events, key=lambda e: e.ts_utc)
            self._cache_ts = now
            self._degraded = False
            self.mark_success()
        except Exception:
            self._degraded = True
            self.mark_error()

    def _ensure_fresh(self, now: float) -> None:
        if now - self._cache_ts > self.cache_ttl_s:
            self.refresh(now)
        if self._cache_ts and now - self._cache_ts > self.stale_after_s:
            self._degraded = True

    def relevant_currencies(self, symbol: str) -> tuple[str, str]:
        return split_currencies(symbol)

    def status(self, symbol: str, now: float | None = None) -> EventWindowStatus:
        now = now if now is not None else self.clock.ts()
        self._ensure_fresh(now)
        base, quote = self.relevant_currencies(symbol)
        currencies = {c for c in (base, quote) if c}
        # metals respond to USD events
        if symbol.startswith("XAU") or symbol.startswith("XAG"):
            currencies.add("USD")

        if self._degraded:
            if self.fail_closed:
                return EventWindowStatus(True, "calendar provider degraded (fail-closed)",
                                         provider_degraded=True)
            return EventWindowStatus(False, "calendar provider degraded (fail-open)",
                                     provider_degraded=True)

        high = [e for e in self._cache if e.impact == "HIGH" and e.currency in currencies]
        next_s = None
        last_s = None
        for e in high:
            dt = e.ts_utc - now
            if dt >= 0 and (next_s is None or dt < next_s):
                next_s = dt
            if dt < 0 and (last_s is None or -dt < last_s):
                last_s = -dt

        if next_s is not None and next_s <= self.block_before_s:
            return EventWindowStatus(True, f"high-impact event in {next_s / 60:.0f}min",
                                     seconds_to_next_high_impact=next_s,
                                     seconds_since_last_high_impact=last_s)
        if last_s is not None and last_s <= self.block_after_s:
            return EventWindowStatus(True, f"high-impact event {last_s / 60:.0f}min ago",
                                     seconds_to_next_high_impact=next_s,
                                     seconds_since_last_high_impact=last_s)
        return EventWindowStatus(False, "", seconds_to_next_high_impact=next_s,
                                 seconds_since_last_high_impact=last_s)

"""Session Intelligence Agent.

Session boundaries are defined in local exchange timezones via stdlib
``zoneinfo``, so daylight-saving transitions are handled correctly.
Rollover, Friday-close and Monday-open windows are flagged; a holiday
calendar can be supplied per instrument class.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from datetime import time as dtime
from zoneinfo import ZoneInfo

from ..core.agent import AgentBase
from ..messages.schemas import AgentEnvelope, SessionName, SessionReport

_TZ_SYDNEY = ZoneInfo("Australia/Sydney")
_TZ_TOKYO = ZoneInfo("Asia/Tokyo")
_TZ_LONDON = ZoneInfo("Europe/London")
_TZ_NEWYORK = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class SessionWindow:
    name: SessionName
    tz: ZoneInfo
    start: dtime
    end: dtime

    def contains(self, utc_dt: datetime) -> bool:
        local = utc_dt.astimezone(self.tz)
        t = local.time()
        if self.start <= self.end:
            return self.start <= t < self.end
        return t >= self.start or t < self.end


SESSIONS = [
    SessionWindow(SessionName.SYDNEY, _TZ_SYDNEY, dtime(7, 0), dtime(16, 0)),
    SessionWindow(SessionName.TOKYO, _TZ_TOKYO, dtime(9, 0), dtime(18, 0)),
    SessionWindow(SessionName.LONDON, _TZ_LONDON, dtime(8, 0), dtime(16, 30)),
    SessionWindow(SessionName.NEWYORK, _TZ_NEWYORK, dtime(8, 0), dtime(17, 0)),
]

#: NY 17:00 local — daily FX rollover; spreads widen, swaps applied.
ROLLOVER_WINDOW_MIN = 20


class SessionIntelligenceAgent(AgentBase):
    kind = "sessions"
    name = "intelligence"
    version = "1.1.0"
    purpose = "Resolve active sessions, overlaps, rollover/Friday/Monday windows with DST awareness."

    def __init__(self, holidays_utc_dates: set[str] | None = None, **kw) -> None:
        super().__init__(**kw)
        self.holidays = holidays_utc_dates or set()

    def active_sessions(self, utc_dt: datetime) -> list[SessionName]:
        if utc_dt.weekday() >= 5 and not self._is_sunday_open(utc_dt):
            return []
        return [w.name for w in SESSIONS if w.contains(utc_dt)]

    @staticmethod
    def _is_sunday_open(utc_dt: datetime) -> bool:
        # FX week opens Sunday ~21:00 UTC (Sydney Monday morning).
        return utc_dt.weekday() == 6 and utc_dt.hour >= 21

    def current(self, utc_ts: float | None = None) -> SessionReport:
        t0 = time.monotonic()
        utc_dt = datetime.fromtimestamp(utc_ts if utc_ts is not None else self.clock.ts(), UTC)
        active = self.active_sessions(utc_dt)

        if not active:
            session = SessionName.CLOSED
        elif SessionName.LONDON in active and SessionName.NEWYORK in active:
            session = SessionName.LONDON_NY_OVERLAP
        elif SessionName.TOKYO in active and SessionName.LONDON in active:
            session = SessionName.TOKYO_LONDON_OVERLAP
        elif SessionName.NEWYORK in active:
            session = SessionName.NEWYORK
        elif SessionName.LONDON in active:
            session = SessionName.LONDON
        elif SessionName.TOKYO in active:
            session = SessionName.TOKYO
        else:
            session = SessionName.SYDNEY

        rollover = self._in_rollover_window(utc_dt)
        if rollover and session != SessionName.CLOSED:
            session = SessionName.ROLLOVER

        friday_close = utc_dt.weekday() == 4 and self._ny_local(utc_dt).hour >= 16
        monday_open = (utc_dt.weekday() == 6 and utc_dt.hour >= 21) or (
            utc_dt.weekday() == 0 and utc_dt.hour < 1
        )
        holiday = utc_dt.strftime("%Y-%m-%d") in self.holidays

        latency = self.observe_latency(t0)
        self.mark_success()
        return SessionReport(
            envelope=AgentEnvelope(agent_id=self.agent_id, agent_version=self.version,
                                   ts_utc=utc_dt.timestamp(), latency_ms=latency),
            session=session,
            seconds_to_next_transition=self._seconds_to_next_transition(utc_dt),
            is_rollover_window=rollover,
            is_friday_close_window=friday_close,
            is_monday_open_window=monday_open,
            holiday=holiday,
        )

    @staticmethod
    def _ny_local(utc_dt: datetime) -> datetime:
        return utc_dt.astimezone(_TZ_NEWYORK)

    def _in_rollover_window(self, utc_dt: datetime) -> bool:
        ny = self._ny_local(utc_dt)
        rollover = ny.replace(hour=17, minute=0, second=0, microsecond=0)
        delta = abs((ny - rollover).total_seconds())
        # also check previous day's rollover for the just-after-midnight case
        delta_prev = abs((ny - (rollover - timedelta(days=1))).total_seconds())
        return min(delta, delta_prev) <= ROLLOVER_WINDOW_MIN * 60 / 2

    def _seconds_to_next_transition(self, utc_dt: datetime, horizon_h: int = 24) -> float:
        """Scan forward minute-by-minute for the next session-set change."""
        current = tuple(self.active_sessions(utc_dt))
        probe = utc_dt
        step = timedelta(minutes=1)
        for _ in range(horizon_h * 60):
            probe = probe + step
            if tuple(self.active_sessions(probe)) != current:
                return (probe - utc_dt).total_seconds()
        return float(horizon_h * 3600)

    def session_start_ts(self, utc_ts: float) -> int | None:
        """UTC epoch of the start of the currently dominant session (for
        opening-range/session-level calculations)."""
        utc_dt = datetime.fromtimestamp(utc_ts, UTC)
        active = self.active_sessions(utc_dt)
        for window in reversed(SESSIONS):     # NY > London > Tokyo > Sydney priority
            if window.name in active:
                local = utc_dt.astimezone(window.tz)
                start_local = local.replace(hour=window.start.hour, minute=window.start.minute,
                                            second=0, microsecond=0)
                if start_local > local:
                    start_local -= timedelta(days=1)
                return int(start_local.astimezone(UTC).timestamp())
        return None

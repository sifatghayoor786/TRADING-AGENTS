# Operations Guide

## Modes

| Mode | Signals | Orders | Notes |
|---|---|---|---|
| RESEARCH | offline studies | none | notebooks/CLI research tooling |
| BACKTEST | replayed | simulated with costs | event-driven engine |
| PAPER *(default)* | live pipeline | simulated broker | safe default |
| SHADOW | live pipeline | none | decisions recorded, nothing sent |
| DEMO | live pipeline | MT5 demo account | requires Windows terminal |
| LIVE | live pipeline | real account | triple-interlocked |
| SAFE | evaluation paused | exits only | entered on breakers/agent failure |
| HALTED | stopped | none | terminal state until restart/resume |

## LIVE-mode interlocks (all mandatory)

1. `AEGIS_ENABLE_LIVE=true`
2. `AEGIS_LIVE_CONFIRM_PHRASE=I UNDERSTAND LIVE TRADING RISKS REAL MONEY`
3. `AEGIS_API_ADMIN_TOKEN` set (controls must be authenticated)
4. A trade login — investor/read-only passwords are detected and refused
5. The `MetaTrader5` package installed and a connected terminal
6. Interactive re-typing of the confirmation phrase when `aegis live` starts

LIVE cannot be activated from the dashboard/API; `/api/control/live` always
returns 403 by design. The Self-Audit Agent independently flags a LIVE session
whose interlock trail is missing as `unauthorized_live` (CRITICAL).

## Operating profiles

`AEGIS_PROFILE` ∈ CONSERVATIVE | BALANCED | ACTIVE | HIGH_THROUGHPUT_RESEARCH.
Each profile fixes risk-per-trade, confidence/uncertainty thresholds, universe,
timeframes, position/heat caps, daily trade caps, order-rate caps, cooldowns,
spread/slippage limits and event-block windows (see `core/config.py`).
JSON overrides may be placed in `configs/profiles/<name>.json`.

HIGH_THROUGHPUT_RESEARCH exists to test whether high trade counts (300+/day
across the full universe) can retain positive net expectancy **after costs**.
It is refused outside RESEARCH/BACKTEST/PAPER/DEMO. Its caps are capacity
ceilings, never quotas: no component anywhere generates a trade to meet a
number, and the cost-ratio veto applies at every frequency.

## Risk controls

Per-trade: stop-based sizing from equity; volatility scalar (shrink-only);
instrument/strategy/session risk caps.
Portfolio: max open risk, portfolio heat, currency exposure, correlated-cluster
exposure, position counts, margin utilization floor/ceiling.
Rate: orders/minute, daily trade cap, cooldowns.
Breakers (auto-SAFE): daily loss, weekly loss, max drawdown, consecutive
losses, abnormal slippage, execution errors, stale data, news events.
Quarantine: per-strategy and per-symbol, operator- or audit-triggered.
Emergency flattening: dashboard CLOSE ALL, `aegis close-all`, Telegram
`/close_all` (all require confirmation), plus the EA's local close-all.

## Ledger and database

Development/default: SQLite (WAL) at `AEGIS_DATABASE_URL=sqlite:///aegis.db`.
Every event, observation, debate, decision, risk check, order, broker
response, fill, trade, model, config snapshot and audit finding is recorded
append-only. The `orders.idempotency_key` UNIQUE index is the final duplicate
defence.

Production: run PostgreSQL via `docker-compose up postgres` and point
`AEGIS_DATABASE_URL` at it. The ledger SQL is deliberately portable
(TEXT/REAL/INTEGER, JSON payload columns); the SQLite path is the one
exercised by this repository's test suite — verify the Postgres deployment
with your own smoke run before relying on it.

## Telegram operations (optional)

Set `AEGIS_TELEGRAM_ENABLED=true`, `AEGIS_TELEGRAM_BOT_TOKEN`,
`AEGIS_TELEGRAM_ADMIN_CHAT_ID`. Only the admin chat is answered. Commands:
`/status /positions /risk /agents /performance /pause /resume /safe /halt
/close_all`. Destructive commands need a `/confirm_...` follow-up within 60 s.

## Economic calendar

`AEGIS_CALENDAR_PROVIDER=file` reads a JSON export
(`[{event_id, ts_utc, currency, title, impact}]`). No events are ever
fabricated: with no provider the agent reports itself degraded and, if
`fail_closed` is enabled (recommended for LIVE), blocks entries.

## Recovery

On startup the Execution Agent reconciles ledger order intents against broker
state: orders stuck mid-submission become UNRESOLVED (never blindly resent);
broker positions carrying the AEGIS magic with no ledger fill are flagged as
orphans for the operator. Position snapshots are recorded continuously. The
EA persists processed command ids to disk, so duplicate commands are rejected
across terminal restarts too.

## Daily checklist

1. `aegis doctor` — clean.
2. Dashboard: breaker clear, agents HEALTHY, data fresh.
3. `aegis report` — review attribution by strategy/regime/session.
4. Audit panel: zero CRITICAL findings.
5. Verify calendar provider not degraded before high-impact days.

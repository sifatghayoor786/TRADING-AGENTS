# AEGIS OMEGA SWARM MT5

Autonomous multi-agent quantitative trading, execution, risk, research and
self-audit platform for MetaTrader 5.

AEGIS is a modular trading operating system, not an indicator bot. A swarm of
typed, independently supervised agents analyzes many instruments concurrently,
debates every trade candidate, sizes positions under an independent risk
authority with unconditional veto power, executes through MT5 with idempotent
order handling, manages positions through a swarm of exit specialists, and
records every observation, debate, decision, risk check, order, fill and
outcome in an append-only ledger that all performance figures are computed
from.

> **Honesty first.** Nothing in this repository claims or guarantees
> profitability. Backtest and paper results are labeled by dataset
> (IN_SAMPLE / VALIDATION / WALK_FORWARD / PAPER / DEMO / LIVE) and every
> metric is derived from ledger records, never asserted. The default mode is
> **PAPER**; LIVE mode is triple-interlocked.

## Architecture

```
                          +----------------------------+
   MT5 terminal (Windows) |  Chief Orchestrator        |  FastAPI command centre
   -- MT5Adapter -------> |  - per-symbol async workers| <-- dashboard / CLI /
   or SimBrokerAdapter    |  - heartbeats, SAFE/HALT   |     Telegram ops
                          +------------+---------------+
                                       v  per symbol
  data integrity -> anatomy -> sequences -> structure -> regime -> session -> liquidity
                                       v
                    Strategy Swarm (18 specialists, typed proposals or abstentions)
                                       v
     Debate: Proponent / Opposition / Adversarial Critic -> reliability-weighted consensus
                                       v
                    Supreme Trade Supervisor (deterministic Decision)
                                       v
        Independent Risk Authority (sizing, limits, breakers -- unconditional veto)
                                       v
        Execution Agent (pre-trade revalidation, idempotency, reconciliation)
                                       v
        Position Management Swarm (11 exit specialists; stops never widen)
                                       v
              Append-only Ledger (SQLite/WAL) -> Attribution / Self-Audit
```

The identical pipeline runs live, in paper mode and inside the event-driven
backtester, eliminating research/production skew. A complete MQL5 safety EA
(`mt5/AegisOmegaExecutor.mq5`) provides terminal-side defence in depth:
HMAC-authenticated commands, staleness/duplicate rejection, local risk caps,
heartbeat halt and emergency close-all. It fails closed.

## Quick start (research / paper, any OS)

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
aegis doctor                      # environment health check
aegis init                        # create .env, initialize ledger
aegis backtest --bars 8000        # event-driven backtest (labeled synthetic data)
aegis walk-forward --bars 8000    # walk-forward + Monte Carlo
aegis paper                       # PAPER mode + dashboard at http://127.0.0.1:8787/
pytest -q                         # test suite
```

Real market data: export M1 bars from MT5 (or run `aegis download-history` on
the Windows machine), then `aegis backtest --file data/EURUSD_M1.csv --symbol EURUSD`.

Windows + MetaTrader 5 setup (DEMO/LIVE): see **docs/SETUP_WINDOWS.md**.
Operations, modes and interlocks: **docs/OPERATIONS.md**.
Design details: **docs/ARCHITECTURE.md**.

## Modes

| Mode | Orders placed | Requirements |
|---|---|---|
| RESEARCH / BACKTEST | simulated | none |
| **PAPER** (default) | simulated broker | none |
| SHADOW | none (decisions recorded only) | none |
| DEMO | real MT5 demo account | Windows terminal + demo login |
| LIVE | real money | `AEGIS_ENABLE_LIVE=true` + exact confirmation phrase + admin token + non-investor login + interactive confirmation via `aegis live` |
| SAFE / HALTED | risk-off states | entered automatically on breakers |

## Safety properties (enforced in code and tests)

- Stop-based position sizing only; volatility can only *shrink* size. No
  martingale, no loss-based escalation -- and the Self-Audit Agent quarantines
  any strategy whose ledger history shows post-loss size escalation.
- Independent Risk Authority checks 15+ limits per trade and trips breakers
  for daily/weekly loss, drawdown, consecutive losses, slippage, execution
  errors, stale data and news events.
- Idempotent orders: a ledger unique index makes duplicate submission
  impossible, surviving process restarts.
- Position managers may tighten stops but never widen them (enforced in the
  coordinator and again in the EA).
- Trades below expected-edge-vs-cost thresholds are fatally vetoed in debate.
- Every metric shown anywhere is computed from the trade ledger.

## Repository layout

```
src/aegis_omega/     platform source (agents, broker, risk, execution, ...)
mt5/                 AegisOmegaExecutor.mq5 terminal-side safety EA
dashboard/           command-centre web UI (served by FastAPI)
configs/             profile overrides, sample calendar
tests/               test suite (unit, integration, safety)
docs/                setup, operations and architecture documentation
```

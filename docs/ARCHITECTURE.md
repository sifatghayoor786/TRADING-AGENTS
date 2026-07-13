# Architecture Notes

## Design decisions and trade-offs

**One pipeline, three contexts.** The `SymbolPipeline` (integrity → anatomy →
sequences → structure → regime → session → liquidity → strategies → debate →
supervisor → risk) is the same object in live trading, paper trading and the
event-driven backtester. Trade-off: the backtester is slower than a vectorized
loop; benefit: zero research/production skew, which historically causes more
losses than slow backtests do. A separate vectorized quick-study module exists
to kill weak ideas cheaply before they reach the full engine.

**Typed messages over free text.** Every inter-agent artifact is a validated
Pydantic model carrying the producer's id/version/timestamp/latency plus
confidence, uncertainty and structured evidence. This makes every decision
replayable from the ledger and makes schema drift a test failure instead of a
silent bug.

**Bar-replay backtesting with intrabar OHLC paths.** The simulator walks
O→H→L→C (up bars) or O→L→H→C (down bars), triggering stops/targets/pendings
intrabar deterministically. Trade-off vs tick data: ambiguous bars (both stop
and target inside one bar) resolve by path order rather than true sequence;
the conservative both-touched rule in labeling and the walk-forward layer
bound the impact. Tick-data replay can be added behind the same
`process_bar`/`set_tick` interface.

**Reliability-weighted consensus, not voting.** The consensus engine weights a
strategy's case by a Beta-posterior over its recorded outcomes in the current
(symbol, regime, session) context, with a skeptical prior. Fatal objections
(cost ratio, stale signal, event window, stop-inside-noise, rollover/Friday
traps) veto regardless of score. This encodes "ten correlated signals are one
bet" and "no edge below cost" as structural properties.

**Independent risk with unconditional veto.** The Risk Authority holds no
opinion about setups; it enforces the envelope. Its state (breakers, counters,
quarantine) is separate from the decision path so a bug in strategy code
cannot loosen a limit. The MQL5 EA repeats the most important caps
terminal-side and fails closed, so even a compromised Python process cannot
exceed local volume/position/daily-loss caps or widen a stop.

**SQLite ledger, portable SQL.** WAL-mode SQLite gives an embedded, crash-safe
append-only store with a UNIQUE idempotency index. The SQL avoids
SQLite-specific features so a Postgres deployment is a connection-string
change plus a smoke test (documented, not claimed as verified here).

**Concurrency model.** One asyncio task per symbol preserves per-symbol event
ordering deterministically while symbols progress in parallel; a monitor task
watches heartbeats and snapshots positions. Python-level parallelism is
adequate because per-evaluation compute is numpy-vectorized (sub-millisecond
per symbol/timeframe at the tested sizes).

**ML scope.** The controlled pipeline ships logistic regression and
gradient-boosted stumps on numpy with purged chronological CV + embargo,
calibration measurement, mandatory naive-baseline comparison, a
champion/challenger registry with rollback and PSI drift quarantine. Heavier
model families plug into the same `fit/predict_proba` + registry interface;
they were deliberately not bundled because nothing in validation demonstrated
a benefit that would justify the dependency and audit surface.

## Module map

| Path | Contents |
|---|---|
| `core/` | modes, config+interlocks, clock (UTC + broker offset), JSON logging, agent base, event bus, ids |
| `messages/` | all typed inter-agent schemas |
| `broker/` | adapter contract, MT5 adapter, deterministic simulator, symbol normalization, discovery agent |
| `data/` | bar series, integrity agent, timeframe synthesis, history IO, labeled synthetic generator |
| `features/` | candle anatomy, sequence recognition |
| `structure/` | swings/BOS/CHOCH, ranges/levels/FVG/liquidity, structure agent |
| `regimes/` | probabilistic statistical regime classifier |
| `sessions/` | DST-aware session intelligence |
| `liquidity/` | spread/slippage/rejection execution-quality agent (veto power) |
| `strategies/` | strategy base + 18 specialists + registry |
| `debate/` | proponent, opposition, adversarial critic, consensus engine |
| `supervisor/` | Supreme Trade Supervisor |
| `risk/` | limits, sizing, Risk Authority with breakers/quarantine |
| `portfolio/` | correlation & exposure agent |
| `execution/` | execution agent (idempotency, revalidation, reconciliation), EA file bridge |
| `positions/` | 11 exit managers + coordinator (stops never widen) |
| `backtest/` | event-driven engine, cost simulation, vectorized studies, walk-forward, Monte Carlo |
| `models/` | numpy learners, purged validation, registry with drift detection |
| `research/` | statistical research agent, feature/label factories |
| `events/` | provider-agnostic economic calendar agent |
| `reporting/` | ledger-derived performance attribution |
| `audit/` | self-audit agent (leakage, martingale, bypass, timezone, live authorization) |
| `database/` | append-only ledger |
| `orchestrator/` | symbol pipeline + chief orchestrator |
| `api/` | FastAPI command centre |
| `ops/` | Telegram operations channel |

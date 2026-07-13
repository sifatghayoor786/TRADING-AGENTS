"""AEGIS command-line interface.

Every command is a thin wrapper over platform modules; nothing here
duplicates business logic. ``aegis live`` refuses activation unless all
interlocks pass.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime

from . import __version__
from .core.config import LIVE_CONFIRM_PHRASE, Settings, load_profile
from .core.errors import AegisError, BrokerUnavailableError, ConfigError, LiveInterlockError
from .core.logging import setup_logging
from .core.modes import Mode


def _settings(mode: str | None = None) -> Settings:
    s = Settings()
    if mode is not None:
        object.__setattr__(s, "mode", Mode(mode))
    return s


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


# --------------------------------------------------------------------------- #
# Commands                                                                     #
# --------------------------------------------------------------------------- #


def cmd_doctor(args) -> int:
    """Environment and configuration health check."""
    checks: list[tuple[str, bool, str]] = []
    v = sys.version_info
    checks.append(("python >= 3.11", v >= (3, 11), f"{v.major}.{v.minor}.{v.micro}"))
    for pkg in ("numpy", "pandas", "pydantic", "fastapi", "uvicorn", "httpx"):
        try:
            __import__(pkg)
            checks.append((f"package {pkg}", True, "installed"))
        except ImportError:
            checks.append((f"package {pkg}", False, "MISSING — pip install -e ."))
    mode_needs_mt5 = False
    try:
        s = Settings()
        mode_needs_mt5 = s.mode in (Mode.DEMO, Mode.LIVE)
        checks.append(("configuration", True, f"mode={s.mode.value} profile={s.profile.value}"))
        if s.mode == Mode.LIVE:
            checks.append(("live interlocks", True, "passed"))
    except (ConfigError, LiveInterlockError) as exc:
        checks.append(("configuration", False, str(exc)))
    try:
        import MetaTrader5  # type: ignore # noqa
        checks.append(("MetaTrader5 package", True, "installed (Windows terminal bridge available)"))
    except ImportError:
        # Only a hard failure when the configured mode actually needs it.
        checks.append(("MetaTrader5 package", not mode_needs_mt5,
                       "not installed — required only for DEMO/LIVE on Windows"
                       + (" (REQUIRED for current mode)" if mode_needs_mt5 else " (advisory)")))
    try:
        from .database.ledger import Ledger
        Ledger(":memory:").close()
        checks.append(("ledger schema", True, "initializes"))
    except Exception as exc:
        checks.append(("ledger schema", False, str(exc)))

    ok = all(c[1] for c in checks)
    for name, passed, detail in checks:
        print(f"[{'OK ' if passed else 'FAIL'}] {name}: {detail}")
    print(f"\ndoctor: {'all checks passed' if ok else 'FAILURES PRESENT'}")
    return 0 if ok else 1


def cmd_init(args) -> int:
    """Create .env from template and initialize the ledger."""
    from pathlib import Path

    from .database.ledger import Ledger
    env = Path(".env")
    if not env.exists() and Path(".env.example").exists():
        env.write_text(Path(".env.example").read_text())
        print("created .env from .env.example — edit it before running")
    else:
        print(".env already exists — not overwriting")
    s = Settings()
    from .platform_assembly import _database_path
    path = _database_path(s.database_url)
    Ledger(path).close()
    print(f"ledger initialized at {path}")
    print(f"default mode: {s.mode.value} (PAPER is the safe default)")
    return 0


def cmd_discover_symbols(args) -> int:
    from .broker.discovery import DiscoveryAgent
    from .platform_assembly import build_adapter
    s = _settings()
    adapter = build_adapter(s)
    profile = load_profile(s.profile)
    result = DiscoveryAgent(adapter, s.mt5_investor_password).discover(profile.symbols)
    _print({
        "connected": result.connected,
        "is_demo": result.is_demo,
        "execution_permitted": result.execution_permitted,
        "resolved": {k: v.broker_name for k, v in result.resolved.items()},
        "unresolved": result.unresolved,
        "warnings": result.warnings,
    })
    return 0 if result.connected else 1


def cmd_account_info(args) -> int:
    from .platform_assembly import build_adapter
    adapter = build_adapter(_settings())
    a = adapter.account()
    _print(vars(a))
    return 0


def cmd_download_history(args) -> int:
    from .data.history import download_mt5_history
    from .platform_assembly import build_adapter
    s = _settings()
    adapter = build_adapter(s)
    if not hasattr(adapter, "history_range"):
        print("history download requires the MT5 adapter (Windows terminal); "
              "use CSV import for other environments", file=sys.stderr)
        return 1
    start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=UTC)
    end = datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=UTC)
    path = download_mt5_history(adapter, args.symbol, args.timeframe, start, end)
    print(f"saved {path}")
    return 0


def cmd_validate_data(args) -> int:
    from .data.history import read_csv, validate_history
    bars = read_csv(args.file, args.symbol, args.timeframe)
    report = validate_history(bars)
    _print(report)
    return 0 if report["ok"] else 1


def cmd_build_features(args) -> int:
    import numpy as np

    from .data.history import read_csv
    from .research.features import FEATURE_NAMES, FEATURE_VERSION, build_features, label_direction
    bars = read_csv(args.file, args.symbol, args.timeframe)
    o = np.array([b.open for b in bars])
    h = np.array([b.high for b in bars])
    l = np.array([b.low for b in bars])
    c = np.array([b.close for b in bars])
    X = build_features(o, h, l, c)
    y, valid = label_direction(c, horizon=args.horizon)
    out = args.out or f"data/features_{args.symbol}_{args.timeframe}_{FEATURE_VERSION}.npz"
    from pathlib import Path
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X[valid], y=y[valid], feature_names=FEATURE_NAMES,
             feature_version=FEATURE_VERSION)
    print(f"features {X[valid].shape} labels {int(valid.sum())} -> {out}")
    return 0


def cmd_backtest(args) -> int:
    from .backtest.engine import BacktestConfig, BacktestEngine
    from .database.ledger import Ledger
    from .reporting.attribution import AttributionAgent
    if args.file:
        from .data.history import read_csv
        bars = read_csv(args.file, args.symbol, "M1")
        source = args.file
    else:
        from .data.synthetic import synthetic_m1
        bars = synthetic_m1(symbol=args.symbol, n=args.bars, seed=args.seed)
        source = f"SYNTHETIC(seed={args.seed}) — engine validation only, not market evidence"
    ledger = Ledger(args.ledger) if args.ledger else Ledger(":memory:")
    cfg = BacktestConfig(symbol=args.symbol, run_label=args.label, label="IN_SAMPLE")
    result = BacktestEngine(cfg, ledger=ledger).run(bars)
    summary = AttributionAgent(ledger).summary(mode="BACKTEST", run_label=args.label)
    _print({
        "data_source": source,
        "bars": result.bars_processed,
        "proposals": result.proposals,
        "approved": result.approved_decisions,
        "rejected": result.rejected_decisions,
        "orders_accepted": result.orders_accepted,
        "final_balance": result.final_balance,
        "rejection_reasons": result.rejection_reasons,
        "performance_from_ledger": vars(summary),
    })
    return 0


def cmd_walk_forward(args) -> int:
    from .backtest.engine import BacktestConfig
    from .backtest.walkforward import monte_carlo_resample, walk_forward
    from .database.ledger import Ledger
    if args.file:
        from .data.history import read_csv
        bars = read_csv(args.file, args.symbol, "M1")
        source = args.file
    else:
        from .data.synthetic import synthetic_m1
        bars = synthetic_m1(symbol=args.symbol, n=args.bars, seed=args.seed)
        source = f"SYNTHETIC(seed={args.seed}) — engine validation only"
    ledger = Ledger(":memory:")
    cfg = BacktestConfig(symbol=args.symbol, run_label="wf")
    report = walk_forward(bars, cfg, n_windows=args.windows, ledger=ledger)
    pnls = [t["gross_pnl"] - t["commission"] + t["swap"]
            for w in report.windows for t in ledger.trades(run_label=f"wf-wf{w.index}")]
    _print({
        "data_source": source,
        "label": report.label,
        "windows": [{"index": w.index, "trades": w.trades, "net_pnl": round(w.net_pnl, 2)}
                    for w in report.windows],
        "total_net_pnl": round(report.total_net_pnl, 2),
        "positive_windows": f"{report.positive_windows}/{len(report.windows)}",
        "monte_carlo": monte_carlo_resample(pnls),
    })
    return 0


def _run_platform(mode: str) -> int:
    import uvicorn

    from .api.app import create_app
    from .platform_assembly import build_platform
    s = _settings(mode)
    try:
        platform = build_platform(s)
    except (LiveInterlockError, BrokerUnavailableError, ConfigError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    app = create_app(platform)

    async def main() -> None:
        await platform.orchestrator.start()
        config = uvicorn.Config(app, host=s.api_host, port=s.api_port, log_level="warning")
        server = uvicorn.Server(config)
        print(f"AEGIS {mode} running — dashboard: http://{s.api_host}:{s.api_port}/")
        await server.serve()
        await platform.orchestrator.stop()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("interrupted — platform stopped")
    return 0


def cmd_paper(args) -> int:
    return _run_platform("PAPER")


def cmd_demo(args) -> int:
    return _run_platform("DEMO")


def cmd_shadow(args) -> int:
    return _run_platform("SHADOW")


def cmd_live(args) -> int:
    """LIVE requires every interlock; refuses loudly otherwise."""
    s = Settings()
    problems = []
    if not s.enable_live:
        problems.append("AEGIS_ENABLE_LIVE is not true")
    if s.live_confirm_phrase != LIVE_CONFIRM_PHRASE:
        problems.append("AEGIS_LIVE_CONFIRM_PHRASE missing or wrong")
    if s.mt5_investor_password:
        problems.append("investor password configured — execution impossible")
    if not s.api_admin_token:
        problems.append("AEGIS_API_ADMIN_TOKEN not set")
    try:
        import MetaTrader5  # type: ignore # noqa
    except ImportError:
        problems.append("MetaTrader5 package not installed (Windows + terminal required)")
    if problems:
        print("LIVE ACTIVATION REFUSED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    if input("Type the confirmation phrase to proceed: ").strip() != LIVE_CONFIRM_PHRASE:
        print("phrase mismatch — refused", file=sys.stderr)
        return 2
    return _run_platform("LIVE")


def _api_get(path: str) -> dict | list | None:
    import httpx
    s = Settings()
    try:
        r = httpx.get(f"http://{s.api_host}:{s.api_port}{path}", timeout=5)
        return r.json()
    except httpx.HTTPError:
        return None


def _api_post(path: str, params: dict | None = None) -> dict | None:
    import httpx
    s = Settings()
    try:
        r = httpx.post(f"http://{s.api_host}:{s.api_port}{path}", params=params or {},
                       headers={"X-Aegis-Admin-Token": s.api_admin_token}, timeout=10)
        return r.json()
    except httpx.HTTPError:
        return None


def cmd_status(args) -> int:
    data = _api_get("/api/status")
    if data is None:
        print("no running platform found (is `aegis paper` running?)", file=sys.stderr)
        return 1
    _print(data)
    return 0


def cmd_agents(args) -> int:
    data = _api_get("/api/agents")
    if data is None:
        # offline: show the registered swarm definition instead
        from .strategies.registry import build_swarm
        _print([s.describe() for s in build_swarm()])
        return 0
    _print(data)
    return 0


def cmd_positions(args) -> int:
    data = _api_get("/api/positions")
    if data is None:
        print("no running platform found", file=sys.stderr)
        return 1
    _print(data)
    return 0


def cmd_report(args) -> int:
    from .database.ledger import Ledger
    from .platform_assembly import _database_path
    from .reporting.attribution import AttributionAgent
    ledger = Ledger(_database_path(Settings().database_url))
    attr = AttributionAgent(ledger)
    out = {"summary": vars(attr.summary(mode=args.mode))}
    for dim in ("strategy_id", "symbol", "regime", "session"):
        out[f"by_{dim}"] = {k: vars(v) for k, v in attr.breakdown(dim, mode=args.mode).items()}
    _print(out)
    return 0


def cmd_safe(args) -> int:
    data = _api_post("/api/control/safe")
    print(data if data else "no running platform found")
    return 0 if data else 1


def cmd_halt(args) -> int:
    data = _api_post("/api/control/halt")
    print(data if data else "no running platform found")
    return 0 if data else 1


def cmd_close_all(args) -> int:
    if input("Type exactly 'CLOSE ALL POSITIONS' to confirm: ").strip() != "CLOSE ALL POSITIONS":
        print("refused")
        return 2
    data = _api_post("/api/control/close_all", {"confirm": "CLOSE ALL POSITIONS"})
    print(data if data else "no running platform found")
    return 0 if data else 1


# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aegis", description="AEGIS OMEGA SWARM MT5")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="environment health check").set_defaults(fn=cmd_doctor)
    sub.add_parser("init", help="create .env and initialize the ledger").set_defaults(fn=cmd_init)
    sub.add_parser("discover-symbols", help="resolve universe against broker").set_defaults(fn=cmd_discover_symbols)
    sub.add_parser("account-info", help="show broker account").set_defaults(fn=cmd_account_info)

    d = sub.add_parser("download-history", help="download bars from MT5 terminal")
    d.add_argument("--symbol", required=True)
    d.add_argument("--timeframe", default="M1")
    d.add_argument("--start", required=True, help="YYYY-MM-DD")
    d.add_argument("--end", required=True, help="YYYY-MM-DD")
    d.set_defaults(fn=cmd_download_history)

    v = sub.add_parser("validate-data", help="run integrity checks over a CSV")
    v.add_argument("--file", required=True)
    v.add_argument("--symbol", required=True)
    v.add_argument("--timeframe", default="M1")
    v.set_defaults(fn=cmd_validate_data)

    f = sub.add_parser("build-features", help="build versioned ML features from a CSV")
    f.add_argument("--file", required=True)
    f.add_argument("--symbol", required=True)
    f.add_argument("--timeframe", default="M1")
    f.add_argument("--horizon", type=int, default=10)
    f.add_argument("--out", default=None)
    f.set_defaults(fn=cmd_build_features)

    b = sub.add_parser("backtest", help="event-driven backtest (CSV or labeled synthetic)")
    b.add_argument("--symbol", default="EURUSD")
    b.add_argument("--file", default=None, help="M1 CSV; omit for labeled synthetic data")
    b.add_argument("--bars", type=int, default=5000)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--label", default="cli")
    b.add_argument("--ledger", default=None, help="persist results to this sqlite file")
    b.set_defaults(fn=cmd_backtest)

    w = sub.add_parser("walk-forward", help="walk-forward validation + Monte Carlo")
    w.add_argument("--symbol", default="EURUSD")
    w.add_argument("--file", default=None)
    w.add_argument("--bars", type=int, default=8000)
    w.add_argument("--seed", type=int, default=7)
    w.add_argument("--windows", type=int, default=4)
    w.set_defaults(fn=cmd_walk_forward)

    sub.add_parser("paper", help="run PAPER mode with dashboard").set_defaults(fn=cmd_paper)
    sub.add_parser("demo", help="run DEMO mode (requires MT5 demo account)").set_defaults(fn=cmd_demo)
    sub.add_parser("shadow", help="run SHADOW mode (decisions, no orders)").set_defaults(fn=cmd_shadow)
    sub.add_parser("live", help="run LIVE mode (all interlocks required)").set_defaults(fn=cmd_live)

    sub.add_parser("status", help="status of the running platform").set_defaults(fn=cmd_status)
    sub.add_parser("agents", help="agent registry / health").set_defaults(fn=cmd_agents)
    sub.add_parser("positions", help="open positions").set_defaults(fn=cmd_positions)

    r = sub.add_parser("report", help="performance report from the ledger")
    r.add_argument("--mode", default=None)
    r.set_defaults(fn=cmd_report)

    sub.add_parser("safe", help="switch running platform to SAFE mode").set_defaults(fn=cmd_safe)
    sub.add_parser("halt", help="halt the running platform").set_defaults(fn=cmd_halt)
    sub.add_parser("close-all", help="emergency close all positions").set_defaults(fn=cmd_close_all)
    return p


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except AegisError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

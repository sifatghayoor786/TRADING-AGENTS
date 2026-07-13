"""History acquisition: MT5 downloader, CSV importer and quality validation."""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path

from ..core.logging import get_logger
from ..messages.schemas import BarMsg
from .bars import TIMEFRAME_SECONDS
from .integrity import DataIntegrityAgent

log = get_logger(__name__)


def download_mt5_history(adapter, symbol: str, timeframe: str, start: datetime, end: datetime,
                         out_dir: str | Path = "data/history") -> Path:
    """Pull bars from a connected MT5 terminal and persist to CSV."""
    bars = adapter.history_range(symbol, timeframe, start, end)
    path = Path(out_dir) / f"{symbol}_{timeframe}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(bars, path)
    log.info("downloaded %d bars %s %s -> %s", len(bars), symbol, timeframe, path)
    return path


def write_csv(bars: list[BarMsg], path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts_open", "open", "high", "low", "close", "tick_volume", "spread_points"])
        for b in bars:
            w.writerow([b.ts_open, b.open, b.high, b.low, b.close, b.tick_volume, b.spread_points])


def read_csv(path: str | Path, symbol: str, timeframe: str) -> list[BarMsg]:
    """Import bars from CSV. Supports our format and common MT5 exports
    (Date,Time,Open,High,Low,Close,Volume)."""
    bars: list[BarMsg] = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip().lower() for h in next(reader)]
        if "ts_open" in header:
            idx = {name: header.index(name) for name in header}
            for row in reader:
                bars.append(BarMsg(
                    symbol=symbol, timeframe=timeframe,
                    ts_open=int(float(row[idx["ts_open"]])),
                    open=float(row[idx["open"]]), high=float(row[idx["high"]]),
                    low=float(row[idx["low"]]), close=float(row[idx["close"]]),
                    tick_volume=float(row[idx.get("tick_volume", idx["close"])]) if "tick_volume" in idx else 0.0,
                    spread_points=float(row[idx["spread_points"]]) if "spread_points" in idx else 0.0,
                ))
        elif "date" in header:
            di, ti = header.index("date"), header.index("time") if "time" in header else None
            oi, hi, li, ci = (header.index(k) for k in ("open", "high", "low", "close"))
            vi = header.index("volume") if "volume" in header else None
            for row in reader:
                dt_str = row[di] + (" " + row[ti] if ti is not None else " 00:00")
                dt = None
                for fmt in ("%Y.%m.%d %H:%M", "%Y-%m-%d %H:%M", "%Y.%m.%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
                    try:
                        dt = datetime.strptime(dt_str, fmt).replace(tzinfo=UTC)
                        break
                    except ValueError:
                        continue
                if dt is None:
                    raise ValueError(f"unparseable datetime in CSV: {dt_str!r}")
                bars.append(BarMsg(
                    symbol=symbol, timeframe=timeframe, ts_open=int(dt.timestamp()),
                    open=float(row[oi]), high=float(row[hi]), low=float(row[li]),
                    close=float(row[ci]),
                    tick_volume=float(row[vi]) if vi is not None else 0.0,
                ))
        else:
            raise ValueError(f"unrecognized CSV header: {header}")
    return bars


def validate_history(bars: list[BarMsg]) -> dict:
    """Run the integrity agent across a historical series; return a report."""
    agent = DataIntegrityAgent()
    rejected: list[tuple[int, list[str]]] = []
    prev: BarMsg | None = None
    for b in bars:
        verdict = agent.validate_bar(b, prev)
        if not verdict.ok:
            rejected.append((b.ts_open, verdict.reasons))
        prev = b
    tf_s = TIMEFRAME_SECONDS.get(bars[0].timeframe, 60) if bars else 60
    span = (bars[-1].ts_open - bars[0].ts_open) if len(bars) > 1 else 0
    return {
        "bars": len(bars),
        "rejected": len(rejected),
        "rejected_detail": rejected[:50],
        "start": bars[0].ts_open if bars else None,
        "end": bars[-1].ts_open if bars else None,
        "expected_max_bars": span // tf_s + 1 if bars else 0,
        "ok": len(rejected) == 0,
    }

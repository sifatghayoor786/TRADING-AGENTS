"""Timeframe aggregation and custom-period synthesis.

MT5 has no native M2/M3 on many brokers; we synthesize any target
timeframe from M1 bars deterministically, aligned to UTC epoch buckets.
"""

from __future__ import annotations

from ..messages.schemas import BarMsg
from .bars import TIMEFRAME_SECONDS


def bucket_open(ts: int, tf_seconds: int) -> int:
    return (ts // tf_seconds) * tf_seconds


def aggregate(bars_m1: list[BarMsg], target_tf: str) -> list[BarMsg]:
    """Aggregate completed M1 bars into the target timeframe.

    Only fully observable buckets that contain at least one source bar are
    emitted; the trailing partial bucket is emitted with ``complete=False``.
    """
    tf_seconds = TIMEFRAME_SECONDS[target_tf]
    if tf_seconds < 60 or tf_seconds % 60 != 0:
        raise ValueError(f"cannot synthesize {target_tf} from M1")
    if not bars_m1:
        return []

    out: list[BarMsg] = []
    cur_open: int | None = None
    o = h = l = c = 0.0
    vol = 0.0
    spread_sum = 0.0
    count = 0
    symbol = bars_m1[0].symbol

    def flush(complete: bool) -> None:
        nonlocal count
        if cur_open is None or count == 0:
            return
        out.append(
            BarMsg(
                symbol=symbol, timeframe=target_tf, ts_open=cur_open,
                open=o, high=h, low=l, close=c, tick_volume=vol,
                spread_points=spread_sum / count, complete=complete,
            )
        )

    for bar in bars_m1:
        b_open = bucket_open(bar.ts_open, tf_seconds)
        if b_open != cur_open:
            flush(complete=True)
            cur_open = b_open
            o, h, l, c = bar.open, bar.high, bar.low, bar.close
            vol = bar.tick_volume
            spread_sum = bar.spread_points
            count = 1
        else:
            h = max(h, bar.high)
            l = min(l, bar.low)
            c = bar.close
            vol += bar.tick_volume
            spread_sum += bar.spread_points
            count += 1

    # Final bucket: complete only if the last M1 bar closes the bucket.
    last = bars_m1[-1]
    bucket_end = bucket_open(last.ts_open, tf_seconds) + tf_seconds
    flush(complete=(last.ts_open + 60 >= bucket_end))
    return out


class TimeframeSynthesizer:
    """Incrementally maintains synthesized timeframes from an M1 stream."""

    def __init__(self, symbol: str, targets: list[str]) -> None:
        self.symbol = symbol
        self.targets = [t for t in targets if t != "M1"]
        self._current: dict[str, BarMsg | None] = {t: None for t in self.targets}

    def on_m1(self, bar: BarMsg) -> list[BarMsg]:
        """Feed one completed M1 bar; returns any completed higher-TF bars."""
        completed: list[BarMsg] = []
        for tf in self.targets:
            tf_s = TIMEFRAME_SECONDS[tf]
            b_open = bucket_open(bar.ts_open, tf_s)
            cur = self._current[tf]
            if cur is None or cur.ts_open != b_open:
                if cur is not None:
                    completed.append(cur.model_copy(update={"complete": True}))
                self._current[tf] = BarMsg(
                    symbol=self.symbol, timeframe=tf, ts_open=b_open,
                    open=bar.open, high=bar.high, low=bar.low, close=bar.close,
                    tick_volume=bar.tick_volume, spread_points=bar.spread_points,
                    complete=False,
                )
            else:
                self._current[tf] = cur.model_copy(
                    update={
                        "high": max(cur.high, bar.high),
                        "low": min(cur.low, bar.low),
                        "close": bar.close,
                        "tick_volume": cur.tick_volume + bar.tick_volume,
                    }
                )
        return completed

    def forming(self, tf: str) -> BarMsg | None:
        return self._current.get(tf)

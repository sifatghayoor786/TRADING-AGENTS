"""Bar storage: numpy-backed rolling series per (symbol, timeframe)."""

from __future__ import annotations

import numpy as np

from ..messages.schemas import BarMsg

TIMEFRAME_SECONDS: dict[str, int] = {
    "M1": 60, "M2": 120, "M3": 180, "M5": 300, "M15": 900, "M30": 1800,
    "H1": 3600, "H4": 14400, "D1": 86400,
}

#: Timeframes MT5 serves natively; others are synthesized from M1.
NATIVE_TIMEFRAMES = frozenset({"M1", "M5", "M15", "M30", "H1", "H4", "D1"})


class BarSeries:
    """Fixed-capacity rolling OHLCV store with O(1) append."""

    __slots__ = ("symbol", "timeframe", "capacity", "_n", "time", "open", "high",
                 "low", "close", "tick_volume", "spread")

    def __init__(self, symbol: str, timeframe: str, capacity: int = 2000) -> None:
        self.symbol = symbol
        self.timeframe = timeframe
        self.capacity = capacity
        self._n = 0
        self.time = np.zeros(capacity, dtype=np.int64)
        self.open = np.zeros(capacity)
        self.high = np.zeros(capacity)
        self.low = np.zeros(capacity)
        self.close = np.zeros(capacity)
        self.tick_volume = np.zeros(capacity)
        self.spread = np.zeros(capacity)

    def __len__(self) -> int:
        return self._n

    def append(self, bar: BarMsg) -> None:
        if self._n > 0 and bar.ts_open <= int(self.time[self._n - 1]):
            if bar.ts_open == int(self.time[self._n - 1]):
                self._overwrite_last(bar)   # forming bar update
                return
            raise ValueError(f"out-of-order bar for {self.symbol} {self.timeframe}")
        if self._n == self.capacity:
            self._shift()
        i = self._n
        self.time[i] = bar.ts_open
        self.open[i] = bar.open
        self.high[i] = bar.high
        self.low[i] = bar.low
        self.close[i] = bar.close
        self.tick_volume[i] = bar.tick_volume
        self.spread[i] = bar.spread_points
        self._n += 1

    def _overwrite_last(self, bar: BarMsg) -> None:
        i = self._n - 1
        self.open[i] = bar.open
        self.high[i] = bar.high
        self.low[i] = bar.low
        self.close[i] = bar.close
        self.tick_volume[i] = bar.tick_volume
        self.spread[i] = bar.spread_points

    def _shift(self) -> None:
        keep = self.capacity // 2
        for arr in (self.time, self.open, self.high, self.low, self.close,
                    self.tick_volume, self.spread):
            arr[:keep] = arr[self.capacity - keep:]
        self._n = keep

    # ---- views (never copies unless needed) --------------------------------

    def view(self, last: int | None = None) -> dict[str, np.ndarray]:
        n = self._n
        start = 0 if last is None else max(0, n - last)
        return {
            "time": self.time[start:n], "open": self.open[start:n],
            "high": self.high[start:n], "low": self.low[start:n],
            "close": self.close[start:n], "tick_volume": self.tick_volume[start:n],
            "spread": self.spread[start:n],
        }

    def last_bar(self) -> BarMsg | None:
        if self._n == 0:
            return None
        i = self._n - 1
        return BarMsg(
            symbol=self.symbol, timeframe=self.timeframe, ts_open=int(self.time[i]),
            open=float(self.open[i]), high=float(self.high[i]), low=float(self.low[i]),
            close=float(self.close[i]), tick_volume=float(self.tick_volume[i]),
            spread_points=float(self.spread[i]),
        )

    def to_bars(self) -> list[BarMsg]:
        return [
            BarMsg(
                symbol=self.symbol, timeframe=self.timeframe, ts_open=int(self.time[i]),
                open=float(self.open[i]), high=float(self.high[i]), low=float(self.low[i]),
                close=float(self.close[i]), tick_volume=float(self.tick_volume[i]),
                spread_points=float(self.spread[i]),
            )
            for i in range(self._n)
        ]

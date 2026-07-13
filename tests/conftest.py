"""Shared deterministic fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from aegis_omega.broker.sim_adapter import SimBrokerAdapter, SimConfig
from aegis_omega.core.clock import SimClock
from aegis_omega.data.synthetic import synthetic_m1, trending_m1
from aegis_omega.database.ledger import Ledger
from aegis_omega.messages.schemas import BarMsg, TickMsg


@pytest.fixture
def clock() -> SimClock:
    return SimClock(start=1_700_000_000.0)


@pytest.fixture
def ledger() -> Ledger:
    return Ledger(":memory:")


@pytest.fixture
def sim_broker(clock) -> SimBrokerAdapter:
    broker = SimBrokerAdapter(SimConfig(seed=42, slippage_mean_points=1.0,
                                        slippage_std_points=0.0))
    broker.connect()
    broker.set_tick(TickMsg(symbol="EURUSD", ts_utc=clock.ts(), bid=1.10000, ask=1.10008))
    return broker


@pytest.fixture
def bars_m1() -> list[BarMsg]:
    return synthetic_m1(n=600, seed=7)


@pytest.fixture
def trend_bars() -> list[BarMsg]:
    return trending_m1(n=600, direction=1, seed=11)


def arrays(bars: list[BarMsg]) -> dict[str, np.ndarray]:
    return {
        "time": np.array([b.ts_open for b in bars]),
        "open": np.array([b.open for b in bars]),
        "high": np.array([b.high for b in bars]),
        "low": np.array([b.low for b in bars]),
        "close": np.array([b.close for b in bars]),
        "volume": np.array([b.tick_volume for b in bars]),
    }

"""OHLC validation, symbol normalization, timeframe aggregation/synthesis,
stale data detection and history import."""

from __future__ import annotations

import pytest

from aegis_omega.broker.symbols import SymbolResolver, canonicalize, split_currencies
from aegis_omega.data.aggregation import TimeframeSynthesizer, aggregate
from aegis_omega.data.bars import BarSeries
from aegis_omega.data.history import read_csv, validate_history, write_csv
from aegis_omega.data.integrity import DataIntegrityAgent
from aegis_omega.data.synthetic import synthetic_m1
from aegis_omega.messages.schemas import BarMsg, TickMsg


def bar(ts, o, h, l, c, tf="M1", symbol="EURUSD"):
    return BarMsg(symbol=symbol, timeframe=tf, ts_open=ts, open=o, high=h, low=l, close=c)


class TestOHLCValidation:
    def test_valid_bar_accepted(self):
        agent = DataIntegrityAgent()
        assert agent.validate_bar(bar(60, 1.0, 1.2, 0.9, 1.1)).ok

    def test_impossible_ohlc_rejected_by_schema(self):
        with pytest.raises(ValueError):
            bar(60, 1.0, 0.95, 0.9, 1.1)     # open above high

    def test_crossed_quote_rejected_by_schema(self):
        with pytest.raises(ValueError):
            TickMsg(symbol="EURUSD", ts_utc=0, bid=1.1, ask=1.0)

    def test_duplicate_bar_rejected(self):
        agent = DataIntegrityAgent()
        b = bar(60, 1.0, 1.2, 0.9, 1.1)
        assert agent.validate_bar(b).ok
        verdict = agent.validate_bar(b)
        assert not verdict.ok and "duplicate_bar" in verdict.reasons

    def test_out_of_order_bar_rejected(self):
        agent = DataIntegrityAgent()
        assert agent.validate_bar(bar(120, 1.0, 1.2, 0.9, 1.1)).ok
        verdict = agent.validate_bar(bar(60, 1.0, 1.2, 0.9, 1.1))
        assert not verdict.ok and "timestamp_disorder" in verdict.reasons

    def test_missing_bars_detected(self):
        agent = DataIntegrityAgent()
        # Tuesday timestamps: no weekend excuse
        base = 1_700_000_040 - 1_700_000_040 % 60
        assert agent.validate_bar(bar(base, 1.0, 1.2, 0.9, 1.1)).ok
        verdict = agent.validate_bar(bar(base + 600, 1.0, 1.2, 0.9, 1.1))
        assert not verdict.ok and any(r.startswith("missing_bars") for r in verdict.reasons)

    def test_weekend_gap_allowed(self):
        agent = DataIntegrityAgent()
        friday = 1_699_657_140      # 2023-11-10 Fri 23:39 UTC
        friday -= friday % 60
        sunday = friday + 2 * 86400
        assert agent.validate_bar(bar(friday, 1.0, 1.2, 0.9, 1.1)).ok
        assert agent.validate_bar(bar(sunday, 1.0, 1.2, 0.9, 1.1)).ok

    def test_stale_detection(self):
        agent = DataIntegrityAgent(stale_tick_seconds=30)
        t = TickMsg(symbol="EURUSD", ts_utc=1000.0, bid=1.1, ask=1.1001)
        agent.validate_tick(t, now_utc=1000.0)
        assert not agent.is_stale("EURUSD", now_utc=1010.0)
        assert agent.is_stale("EURUSD", now_utc=1031.0)
        assert agent.is_stale("GBPUSD", now_utc=1000.0)     # never seen

    def test_abnormal_spread_flagged(self):
        agent = DataIntegrityAgent(abnormal_spread_multiple=6.0)
        for i in range(50):
            agent.validate_tick(TickMsg(symbol="EURUSD", ts_utc=1000.0 + i,
                                        bid=1.1, ask=1.1001), now_utc=1000.0 + i)
        verdict = agent.validate_tick(TickMsg(symbol="EURUSD", ts_utc=1100.0,
                                              bid=1.1, ask=1.101), now_utc=1100.0)
        assert not verdict.ok and "abnormal_spread" in verdict.reasons

    def test_clock_drift_future_timestamp(self):
        agent = DataIntegrityAgent(max_clock_skew_seconds=300)
        verdict = agent.validate_tick(TickMsg(symbol="EURUSD", ts_utc=10_000.0,
                                              bid=1.1, ask=1.1001), now_utc=1000.0)
        assert not verdict.ok and "clock_drift_future_timestamp" in verdict.reasons


class TestSymbolNormalization:
    @pytest.mark.parametrize("broker,expected", [
        ("EURUSD", "EURUSD"), ("EURUSDm", "EURUSD"), ("EURUSD.a", "EURUSD"),
        ("EURUSD.pro", "EURUSD"), ("eurusd", "EURUSD"),
        ("XAUUSD", "XAUUSD"), ("GOLD", "XAUUSD"), ("GOLDm", "XAUUSD"),
        ("XAGUSD", "XAGUSD"), ("SILVER", "XAGUSD"),
        ("GBPJPY_i", "GBPJPY"), ("mEURUSD", "EURUSD"),
    ])
    def test_canonicalize(self, broker, expected):
        assert canonicalize(broker) == expected

    def test_unknown_symbol_returns_none(self):
        assert canonicalize("BTCUSD") is None
        assert canonicalize("random") is None

    def test_resolver_prefers_shortest(self):
        r = SymbolResolver()
        r.register("EURUSD.pro")
        r.register("EURUSD")
        assert r.broker_name("EURUSD") == "EURUSD"
        assert r.canonical_name("EURUSD.pro") == "EURUSD"

    def test_split_currencies(self):
        assert split_currencies("EURUSD") == ("EUR", "USD")
        assert split_currencies("XAUUSD") == ("XAU", "USD")


class TestAggregation:
    def test_m5_aggregation_ohlc(self):
        bars = [bar(i * 60, 1.0 + i, 1.2 + i, 0.9 + i, 1.1 + i) for i in range(10)]
        m5 = aggregate(bars, "M5")
        assert len(m5) == 2
        first = m5[0]
        assert first.open == bars[0].open
        assert first.close == bars[4].close
        assert first.high == max(b.high for b in bars[:5])
        assert first.low == min(b.low for b in bars[:5])
        assert first.complete

    def test_m2_m3_custom_synthesis(self):
        bars = [bar(i * 60, 1.0, 1.2, 0.9, 1.1) for i in range(12)]
        assert len(aggregate(bars, "M2")) == 6
        assert len(aggregate(bars, "M3")) == 4

    def test_incremental_synthesizer_matches_batch(self):
        bars = synthetic_m1(n=100, seed=3)
        synth = TimeframeSynthesizer("EURUSD", ["M5"])
        completed = []
        for b in bars:
            completed.extend(synth.on_m1(b))
        batch = [b for b in aggregate(bars, "M5") if b.complete]
        assert len(completed) == len(batch)
        for inc, bat in zip(completed, batch, strict=True):
            assert inc.ts_open == bat.ts_open
            assert inc.open == bat.open and inc.close == bat.close
            assert inc.high == bat.high and inc.low == bat.low

    def test_bucket_alignment(self):
        bars = [bar(60, 1.0, 1.2, 0.9, 1.1), bar(120, 1.0, 1.2, 0.9, 1.1)]
        m5 = aggregate(bars, "M5")
        assert m5[0].ts_open == 0


class TestBarSeries:
    def test_append_and_rollover(self):
        s = BarSeries("EURUSD", "M1", capacity=10)
        for i in range(25):
            s.append(bar(i * 60, 1.0, 1.2, 0.9, 1.1))
        assert len(s) <= 10
        assert int(s.time[len(s) - 1]) == 24 * 60

    def test_out_of_order_append_raises(self):
        s = BarSeries("EURUSD", "M1")
        s.append(bar(120, 1.0, 1.2, 0.9, 1.1))
        with pytest.raises(ValueError):
            s.append(bar(60, 1.0, 1.2, 0.9, 1.1))

    def test_forming_bar_overwrite(self):
        s = BarSeries("EURUSD", "M1")
        s.append(bar(60, 1.0, 1.2, 0.9, 1.1))
        s.append(bar(60, 1.0, 1.3, 0.9, 1.25))
        assert len(s) == 1
        assert s.close[0] == 1.25


class TestHistoryIO:
    def test_csv_roundtrip(self, tmp_path):
        bars = synthetic_m1(n=50, seed=5)
        path = tmp_path / "test.csv"
        write_csv(bars, path)
        loaded = read_csv(path, "EURUSD", "M1")
        assert len(loaded) == 50
        assert loaded[0].open == bars[0].open
        assert loaded[-1].close == bars[-1].close

    def test_mt5_export_format(self, tmp_path):
        path = tmp_path / "mt5.csv"
        path.write_text("Date,Time,Open,High,Low,Close,Volume\n"
                        "2023.11.14,22:14,1.1000,1.1010,1.0990,1.1005,120\n")
        loaded = read_csv(path, "EURUSD", "M1")
        assert len(loaded) == 1 and loaded[0].close == 1.1005

    def test_validate_history_clean(self):
        report = validate_history(synthetic_m1(n=100, seed=5))
        assert report["ok"] and report["bars"] == 100

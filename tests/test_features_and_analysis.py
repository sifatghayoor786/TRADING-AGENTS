"""Candle anatomy, sequences, structure, regimes, sessions, liquidity,
no-lookahead guarantees and the feature/label factory."""

from __future__ import annotations

import numpy as np
import pytest

from aegis_omega.features.anatomy import CandleAnatomyAgent
from aegis_omega.features.sequences import detect_sequences
from aegis_omega.liquidity.quality import LiquidityAgent
from aegis_omega.messages.schemas import RegimeLabel, SessionName, TickMsg
from aegis_omega.regimes.classifier import RegimeClassifier
from aegis_omega.research.features import build_features, label_direction, label_triple_barrier
from aegis_omega.sessions.intel import SessionIntelligenceAgent
from aegis_omega.structure.levels import detect_fvg, detect_range
from aegis_omega.structure.swings import analyze_structure, find_swings
from tests.conftest import arrays


class TestCandleAnatomy:
    def test_basic_metrics(self):
        a = CandleAnatomyAgent().compute(
            np.array([1.0, 1.0]), np.array([1.4, 1.2]),
            np.array([0.9, 0.9]), np.array([1.2, 0.95]))
        # bar 0: o=1.0 h=1.4 l=0.9 c=1.2 -> body .2, range .5, uw .2, lw .1
        assert a.body[0] == pytest.approx(0.2)
        assert a.range_[0] == pytest.approx(0.5)
        assert a.upper_wick[0] == pytest.approx(0.2)
        assert a.lower_wick[0] == pytest.approx(0.1)
        assert a.body_to_range[0] == pytest.approx(0.4)
        assert a.close_location[0] == pytest.approx(0.6)
        assert a.direction[0] == 1 and a.direction[1] == -1

    def test_doji_zero_range_safe(self):
        a = CandleAnatomyAgent().compute(
            np.array([1.0]), np.array([1.0]), np.array([1.0]), np.array([1.0]))
        assert a.body_to_range[0] == 0.0
        assert np.isfinite(a.close_location[0])

    def test_no_lookahead_in_anatomy(self, bars_m1):
        """Prefix invariance: metrics at bar i must not change when future
        bars are appended."""
        ar = arrays(bars_m1)
        agent = CandleAnatomyAgent()
        full = agent.compute(ar["open"], ar["high"], ar["low"], ar["close"], ar["volume"])
        cut = 300
        partial = agent.compute(ar["open"][:cut], ar["high"][:cut],
                                ar["low"][:cut], ar["close"][:cut], ar["volume"][:cut])
        for field in ("body", "atr", "directional_efficiency", "displacement_score",
                      "range_percentile"):
            np.testing.assert_allclose(getattr(full, field)[:cut], getattr(partial, field),
                                       rtol=1e-10, err_msg=f"lookahead in {field}")


class TestSequences:
    def test_impulse_detection(self):
        """Impulse requires displacement: bodies must exceed the recent
        average, so quiet bars followed by three large directional bars."""
        n = 40
        bodies = np.full(n, 0.0002)
        bodies[-3:] = 0.0015                 # 3 displacement bars at the end
        o = np.empty(n)
        c = np.empty(n)
        px = 1.0
        for i in range(n):
            o[i] = px
            c[i] = px + bodies[i]
            px = c[i]
        h = c + 0.00005
        l = o - 0.00005
        a = CandleAnatomyAgent().compute(o, h, l, c)
        flags = detect_sequences(o, h, l, c, a)
        assert flags.impulse and flags.impulse_direction == 1
        assert flags.trend_bar_sequence > 0

    def test_sweep_and_reclaim(self):
        n = 30
        o = np.full(n, 1.0)
        h = np.full(n, 1.0005)
        l = np.full(n, 0.9995)
        c = np.full(n, 1.0001)
        # last bar sweeps below the prior low and closes back inside
        o[-1], l[-1], c[-1], h[-1] = 1.0, 0.9970, 1.0002, 1.0004
        a = CandleAnatomyAgent().compute(o, h, l, c)
        flags = detect_sequences(o, h, l, c, a)
        assert flags.sweep_and_reclaim and flags.sweep_direction == 1


class TestStructure:
    def test_swing_detection_no_repaint(self):
        h = np.array([1, 2, 3, 2, 1, 2, 3, 4, 3, 2], dtype=float)
        l = h - 0.5
        swings = find_swings(h, l, k=2)
        highs = [s for s in swings if s.kind == "high"]
        assert any(s.index == 2 for s in highs)
        for s in swings:
            assert s.confirmed_at == s.index + 2      # confirmation lag documented

    def test_uptrend_classified(self, trend_bars):
        ar = arrays(trend_bars)
        st = analyze_structure(ar["high"], ar["low"], ar["close"])
        assert st.trend_direction == 1

    def test_range_and_premium_discount(self):
        c = np.array([1.0, 1.1, 1.05, 1.08])
        h = c + 0.01
        l = c - 0.01
        r = detect_range(h, l, c, atr=0.02, lookback=4)
        assert r.high == pytest.approx(1.11)
        assert r.low == pytest.approx(0.99)
        assert r.in_premium == (c[-1] > r.equilibrium)

    def test_fvg_detection(self):
        # bullish FVGs at i=2 (1.00-1.06) and i=3 (1.05-1.08); the detector
        # reports the MOST RECENT unfilled gap.
        h = np.array([1.00, 1.05, 1.10, 1.11, 1.12])
        l = np.array([0.99, 1.02, 1.06, 1.08, 1.09])
        below, above = detect_fvg(h, l)
        assert below is not None
        lo, hi = below
        assert lo == pytest.approx(1.05) and hi == pytest.approx(1.08)

    def test_fvg_filled_gap_excluded(self):
        # gap forms then price trades back through it -> not reported
        h = np.array([1.00, 1.05, 1.10, 1.11, 1.12])
        l = np.array([0.99, 1.02, 1.06, 0.99, 1.09])
        below, _ = detect_fvg(h, l)
        assert below is None


class TestRegimes:
    def _classify(self, bars):
        ar = arrays(bars)
        an = CandleAnatomyAgent().compute(ar["open"], ar["high"], ar["low"], ar["close"])
        st = analyze_structure(ar["high"], ar["low"], ar["close"])
        return RegimeClassifier().classify("EURUSD", "M1", an, st)

    def test_probabilities_sum_to_one(self, bars_m1):
        report = self._classify(bars_m1)
        assert sum(report.probabilities.values()) == pytest.approx(1.0, abs=0.01)
        assert 0 <= report.confidence <= 1

    def test_trend_series_classified_as_trend(self, trend_bars):
        report = self._classify(trend_bars)
        assert report.label in (RegimeLabel.STRONG_TREND, RegimeLabel.WEAK_TREND,
                                RegimeLabel.ORDERLY_PULLBACK_TREND)

    def test_insufficient_data_unknown(self):
        from aegis_omega.data.synthetic import synthetic_m1
        report = self._classify(synthetic_m1(n=10))
        assert report.label == RegimeLabel.UNKNOWN

    def test_spread_distortion_dominates(self, bars_m1):
        ar = arrays(bars_m1)
        an = CandleAnatomyAgent().compute(ar["open"], ar["high"], ar["low"], ar["close"])
        st = analyze_structure(ar["high"], ar["low"], ar["close"])
        report = RegimeClassifier().classify("EURUSD", "M1", an, st, spread_percentile=99.9)
        assert report.probabilities[RegimeLabel.SPREAD_DISTORTED.value] > 0.15


class TestSessions:
    def test_london_hours(self):
        agent = SessionIntelligenceAgent()
        # 2023-11-14 10:00 UTC is London morning (winter, GMT)
        report = agent.current(1_699_956_000)
        assert report.session in (SessionName.LONDON, SessionName.TOKYO_LONDON_OVERLAP)

    def test_weekend_closed(self):
        agent = SessionIntelligenceAgent()
        # 2023-11-11 was a Saturday
        report = agent.current(1_699_704_000)
        assert report.session == SessionName.CLOSED

    def test_london_ny_overlap(self):
        agent = SessionIntelligenceAgent()
        # 2023-11-14 15:00 UTC: London + NY both open
        report = agent.current(1_699_974_000)
        assert report.session == SessionName.LONDON_NY_OVERLAP

    def test_dst_awareness(self):
        agent = SessionIntelligenceAgent()
        # July: London is BST (UTC+1); 07:30 UTC = 08:30 local -> London open
        summer = agent.active_sessions(__import__("datetime").datetime(
            2023, 7, 12, 7, 30, tzinfo=__import__("datetime").UTC))
        assert SessionName.LONDON in summer
        # January: 07:30 UTC = 07:30 GMT -> before London open
        winter = agent.active_sessions(__import__("datetime").datetime(
            2023, 1, 11, 7, 30, tzinfo=__import__("datetime").UTC))
        assert SessionName.LONDON not in winter


class TestLiquidity:
    def test_wide_spread_vetoed_by_strategy_limit(self):
        agent = LiquidityAgent()
        report = agent.assess("EURUSD", current_spread_points=50,
                              max_acceptable_spread_points=20)
        assert report.veto and "exceeds strategy limit" in report.veto_reason

    def test_constant_spread_mid_percentile(self):
        agent = LiquidityAgent()
        for i in range(100):
            agent.on_tick(TickMsg(symbol="EURUSD", ts_utc=float(i),
                                  bid=1.1, ask=1.1 + 8e-5), point=1e-5)
        report = agent.assess("EURUSD", current_spread_points=8.0)
        assert 40 <= report.spread_percentile <= 60
        assert not report.veto

    def test_spread_spike_high_percentile_veto(self):
        agent = LiquidityAgent(max_spread_percentile=80)
        for i in range(100):
            agent.on_tick(TickMsg(symbol="EURUSD", ts_utc=float(i),
                                  bid=1.1, ask=1.1 + 8e-5), point=1e-5)
        report = agent.assess("EURUSD", current_spread_points=40.0)
        assert report.spread_percentile > 95 and report.veto

    def test_rejection_probability_veto(self):
        agent = LiquidityAgent(max_rejection_probability=0.2)
        for _ in range(10):
            agent.on_execution("EURUSD", accepted=False)
        report = agent.assess("EURUSD", current_spread_points=8.0)
        assert report.veto and "rejection" in report.veto_reason


class TestFeatureFactory:
    def test_labels_never_use_unavailable_future(self, bars_m1):
        ar = arrays(bars_m1)
        y, valid = label_direction(ar["close"], horizon=10)
        assert not valid[-10:].any()          # tail without full horizon is masked
        assert valid[:-10].all()

    def test_feature_prefix_invariance(self, bars_m1):
        ar = arrays(bars_m1)
        X_full = build_features(ar["open"], ar["high"], ar["low"], ar["close"])
        cut = 300
        X_cut = build_features(ar["open"][:cut], ar["high"][:cut],
                               ar["low"][:cut], ar["close"][:cut])
        np.testing.assert_allclose(X_full[:cut], X_cut, rtol=1e-10)

    def test_triple_barrier_labels(self, trend_bars):
        ar = arrays(trend_bars)
        an = CandleAnatomyAgent().compute(ar["open"], ar["high"], ar["low"], ar["close"])
        y, valid = label_triple_barrier(ar["close"], ar["high"], ar["low"], an.atr)
        assert valid.sum() > 100
        # uptrending series should produce mostly positive labels
        assert y[valid].mean() > 0.5

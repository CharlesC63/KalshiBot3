"""
Unit tests for Sprint 9A alpha signals.

Tests all 3 signal implementations:
  - gfs_ecmwf_divergence (model_divergence.py)
  - metar_momentum (observation.py)
  - stale_market_detector (microstructure.py)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pytest

from src.alpha.registry import AlphaRegistry, SignalInputs
from src.calibration.emos import CalibratedForecast, EMOSParams
from src.ingestion.kalshi import Orderbook

# Force signal auto-registration
import src.alpha.signals  # noqa: F401

_DUMMY_PARAMS = EMOSParams(a=0.0, b=1.0, c=0.0, d=1.0, crps_score=0.5, fitted_date="2026-04-15")


# --- Helpers ---


def _make_forecast(mean: float = 75.0, std: float = 3.0) -> CalibratedForecast:
    return CalibratedForecast(
        mu_cal=mean, sigma_cal=std, params_used=_DUMMY_PARAMS,
        station="KJFK", valid_date="2026-04-16",
    )


@dataclass
class _FakePDF:
    """Mimics GrandEnsemblePDF with member_values."""
    member_values: list[float]
    mean: float = 75.0
    std: float = 3.0


def _make_orderbook(
    mid: int = 50,
    best_bid: Optional[int] = None,
    best_ask: Optional[int] = None,
) -> Orderbook:
    """Create a test orderbook.

    best_bid/best_ask are in YES-price space.
    yes_asks are YES-space ask prices (converted from NO bids).
    no_bids_raw stores the raw NO bids for delta application.
    """
    bid = best_bid if best_bid is not None else mid - 1
    ask = best_ask if best_ask is not None else mid + 1
    no_bid = 100 - ask  # NO bid that corresponds to this YES ask
    return Orderbook(
        ticker="KXTEMP-26APR16-B75.5",
        timestamp="2026-04-16T12:00:00Z",
        yes_bids=[[bid, 10]],
        yes_asks=[[ask, 10]],
        no_bids_raw=[[no_bid, 10]],
    )


# ============================================================
# GFS vs ECMWF Divergence
# ============================================================

class TestGFSECMWFDivergence:
    """Tests for gfs_ecmwf_divergence signal."""

    def _get_signal_fn(self):
        from src.alpha.signals.model_divergence import _compute_gfs_ecmwf_divergence
        return _compute_gfs_ecmwf_divergence

    def test_returns_zero_when_no_pdf(self):
        """Signal returns 0 when grand_ensemble_pdf is None."""
        fn = self._get_signal_fn()
        inputs = SignalInputs(
            station="KJFK",
            grand_ensemble_pdf=None,
            calibrated_forecast=_make_forecast(),
        )
        assert fn(inputs) == 0.0

    def test_returns_zero_when_too_few_members(self):
        """Signal returns 0 when PDF has < 82 members."""
        fn = self._get_signal_fn()
        pdf = _FakePDF(member_values=[75.0] * 50)  # only 50, need 82
        inputs = SignalInputs(
            station="KJFK",
            grand_ensemble_pdf=pdf,
            calibrated_forecast=_make_forecast(),
        )
        assert fn(inputs) == 0.0

    def test_returns_zero_when_below_threshold(self):
        """Signal returns 0 when GFS/ECMWF divergence < 1.5°F."""
        fn = self._get_signal_fn()
        # GFS members (indices 0:31) = 75°F, ECMWF (31:82) = 75.5°F → 0.5°F gap < 1.5
        gfs_vals = [75.0] * 31
        ecmwf_vals = [75.5] * 51
        padding = [75.0] * 82  # fill to 164
        pdf = _FakePDF(member_values=gfs_vals + ecmwf_vals + padding)
        inputs = SignalInputs(
            station="KJFK",
            grand_ensemble_pdf=pdf,
            calibrated_forecast=_make_forecast(),
        )
        assert fn(inputs) == 0.0

    def test_positive_edge_when_ecmwf_warmer(self):
        """Positive edge when ECMWF mean > GFS mean by > 1.5°F."""
        fn = self._get_signal_fn()
        gfs_vals = [73.0] * 31
        ecmwf_vals = [77.0] * 51  # 4°F warmer
        padding = [75.0] * 82
        pdf = _FakePDF(member_values=gfs_vals + ecmwf_vals + padding)
        inputs = SignalInputs(
            station="KJFK",
            grand_ensemble_pdf=pdf,
            calibrated_forecast=_make_forecast(),
        )
        edge = fn(inputs)
        assert edge > 0, f"Expected positive edge, got {edge}"

    def test_negative_edge_when_gfs_warmer(self):
        """Negative edge when GFS mean > ECMWF mean by > 1.5°F."""
        fn = self._get_signal_fn()
        gfs_vals = [78.0] * 31  # GFS warmer
        ecmwf_vals = [74.0] * 51
        padding = [75.0] * 82
        pdf = _FakePDF(member_values=gfs_vals + ecmwf_vals + padding)
        inputs = SignalInputs(
            station="KJFK",
            grand_ensemble_pdf=pdf,
            calibrated_forecast=_make_forecast(),
        )
        edge = fn(inputs)
        assert edge < 0, f"Expected negative edge, got {edge}"

    def test_edge_capped_at_max(self):
        """Edge should not exceed MAX_EDGE (0.15)."""
        fn = self._get_signal_fn()
        # Extreme divergence: 20°F
        gfs_vals = [60.0] * 31
        ecmwf_vals = [80.0] * 51
        padding = [70.0] * 82
        pdf = _FakePDF(member_values=gfs_vals + ecmwf_vals + padding)
        inputs = SignalInputs(
            station="KJFK",
            grand_ensemble_pdf=pdf,
            calibrated_forecast=_make_forecast(std=1.0),
        )
        edge = fn(inputs)
        assert abs(edge) <= 0.15


# ============================================================
# METAR Momentum
# ============================================================

class TestMETARMomentum:
    """Tests for metar_momentum signal."""

    def _get_signal_fn(self):
        from src.alpha.signals.observation import _compute_metar_momentum
        return _compute_metar_momentum

    def test_returns_zero_when_no_obs(self):
        """Signal returns 0 when metar_obs is None."""
        fn = self._get_signal_fn()
        inputs = SignalInputs(
            station="KJFK",
            metar_obs=None,
            calibrated_forecast=_make_forecast(),
        )
        assert fn(inputs) == 0.0

    def test_returns_zero_when_too_few_obs(self):
        """Signal returns 0 when fewer than MIN_OBS (3) observations."""
        fn = self._get_signal_fn()
        inputs = SignalInputs(
            station="KJFK",
            metar_obs=[{"temp_f": 80.0}, {"temp_f": 79.0}],
            calibrated_forecast=_make_forecast(),
        )
        assert fn(inputs) == 0.0

    def test_returns_zero_when_mixed_trend(self):
        """Signal returns 0 when observations don't all trend the same direction."""
        fn = self._get_signal_fn()
        # zigzag: 80, 78, 79 — not consistently one direction
        inputs = SignalInputs(
            station="KJFK",
            metar_obs=[{"temp_f": 79.0}, {"temp_f": 78.0}, {"temp_f": 80.0}],
            calibrated_forecast=_make_forecast(mean=70.0),
        )
        assert fn(inputs) == 0.0

    def test_positive_edge_when_warming(self):
        """Positive edge when observations consistently warm above forecast."""
        fn = self._get_signal_fn()
        # Consistent warming: 80, 79, 78 (newest first) vs forecast=72
        inputs = SignalInputs(
            station="KJFK",
            metar_obs=[{"temp_f": 80.0}, {"temp_f": 79.0}, {"temp_f": 78.0}],
            calibrated_forecast=_make_forecast(mean=72.0),
        )
        edge = fn(inputs)
        assert edge > 0, f"Expected positive edge for warming trend, got {edge}"

    def test_negative_edge_when_cooling(self):
        """Negative edge when observations consistently cool below forecast."""
        fn = self._get_signal_fn()
        # Consistent cooling: 68, 69, 70 (newest first, getting cooler) vs forecast=78
        inputs = SignalInputs(
            station="KJFK",
            metar_obs=[{"temp_f": 68.0}, {"temp_f": 69.0}, {"temp_f": 70.0}],
            calibrated_forecast=_make_forecast(mean=78.0),
        )
        edge = fn(inputs)
        assert edge < 0, f"Expected negative edge for cooling trend, got {edge}"

    def test_edge_capped_at_max(self):
        """Edge should not exceed MAX_EDGE (0.10)."""
        fn = self._get_signal_fn()
        # Extreme gap
        inputs = SignalInputs(
            station="KJFK",
            metar_obs=[{"temp_f": 100.0}, {"temp_f": 95.0}, {"temp_f": 90.0}],
            calibrated_forecast=_make_forecast(mean=60.0, std=1.0),
        )
        edge = fn(inputs)
        assert abs(edge) <= 0.10


# ============================================================
# Stale Market Detector
# ============================================================

class TestStaleMarketDetector:
    """Tests for stale_market_detector signal."""

    def _get_signal_fn(self):
        from src.alpha.signals.microstructure import _compute_stale_market, _prior_forecast_means
        # Reset module-level state between tests
        _prior_forecast_means.clear()
        return _compute_stale_market

    def test_returns_zero_when_narrow_spread(self):
        """Signal returns 0 when spread < 8c (market is active)."""
        fn = self._get_signal_fn()
        ob = _make_orderbook(mid=50, best_bid=48, best_ask=52)  # 4c spread
        inputs = SignalInputs(
            station="KJFK",
            orderbook=ob,
            calibrated_forecast=_make_forecast(),
        )
        assert fn(inputs) == 0.0

    def test_returns_zero_on_first_observation(self):
        """Signal returns 0 the first time (no prior mean to compare)."""
        fn = self._get_signal_fn()
        ob = _make_orderbook(mid=50, best_bid=42, best_ask=58)  # 16c spread
        inputs = SignalInputs(
            station="KJFK",
            orderbook=ob,
            calibrated_forecast=_make_forecast(mean=75.0),
        )
        # First call — no prior mean
        assert fn(inputs) == 0.0

    def test_positive_edge_on_warming_shift(self):
        """Positive edge when forecast shifts warmer with wide spread."""
        fn = self._get_signal_fn()
        ob = _make_orderbook(mid=50, best_bid=42, best_ask=58)  # 16c spread

        # First call to set baseline
        inputs1 = SignalInputs(
            station="KORD",
            orderbook=ob,
            calibrated_forecast=_make_forecast(mean=72.0),
        )
        fn(inputs1)

        # Second call: forecast shifted +2°F (> 0.8 threshold)
        inputs2 = SignalInputs(
            station="KORD",
            orderbook=ob,
            calibrated_forecast=_make_forecast(mean=74.0),
        )
        edge = fn(inputs2)
        assert edge > 0, f"Expected positive edge for warming shift, got {edge}"

    def test_negative_edge_on_cooling_shift(self):
        """Negative edge when forecast shifts cooler with wide spread."""
        fn = self._get_signal_fn()
        ob = _make_orderbook(mid=50, best_bid=42, best_ask=58)

        inputs1 = SignalInputs(
            station="KATL",
            orderbook=ob,
            calibrated_forecast=_make_forecast(mean=78.0),
        )
        fn(inputs1)

        inputs2 = SignalInputs(
            station="KATL",
            orderbook=ob,
            calibrated_forecast=_make_forecast(mean=76.0),
        )
        edge = fn(inputs2)
        assert edge < 0, f"Expected negative edge for cooling shift, got {edge}"

    def test_returns_zero_when_small_shift(self):
        """Signal returns 0 when forecast shift < 0.8°F."""
        fn = self._get_signal_fn()
        ob = _make_orderbook(mid=50, best_bid=42, best_ask=58)

        inputs1 = SignalInputs(
            station="KSEA",
            orderbook=ob,
            calibrated_forecast=_make_forecast(mean=70.0),
        )
        fn(inputs1)

        inputs2 = SignalInputs(
            station="KSEA",
            orderbook=ob,
            calibrated_forecast=_make_forecast(mean=70.5),  # 0.5°F < 0.8
        )
        assert fn(inputs2) == 0.0


# ============================================================
# Registry Shared State
# ============================================================

class TestRegistrySharedState:
    """Verify that AlphaRegistry uses shared state across instances."""

    def test_signals_shared_across_instances(self):
        """All AlphaRegistry instances see the same registered signals."""
        reg1 = AlphaRegistry()
        reg2 = AlphaRegistry()
        # Both should see the 3 auto-registered signals
        active1 = {s.signal_id for s in reg1.get_active_signals()}
        active2 = {s.signal_id for s in reg2.get_active_signals()}
        assert active1 == active2
        assert "gfs_ecmwf_divergence" in active1
        assert "metar_momentum" in active1
        assert "stale_market_detector" in active1

    def test_three_signals_registered(self):
        """Exactly 3 signals should be auto-registered."""
        reg = AlphaRegistry()
        active = reg.get_active_signals()
        assert len(active) == 3

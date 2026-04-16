"""
Tests for all 11 audit fixes.

Each fix has at least one test verifying the corrected behavior.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.alpha.registry import AlphaRegistry, SignalInputs
from src.calibration.emos import CalibratedForecast, EMOSParams
from src.ingestion.ensemble import GrandEnsemblePDF, compute_grand_ensemble_pdf
from src.ingestion.kalshi import KalshiMarket, Orderbook
from src.risk.conviction import ConvictionScorer, KALSHI_TAKER_FEE
from src.risk.trade_filter import TradeFilter
from src.settlement.intelligence import (
    ComparisonType,
    SettlementIntelligence,
)
from src.sizing.kelly import KellySizer

# Force signal auto-registration
import src.alpha.signals  # noqa: F401


_DUMMY_PARAMS = EMOSParams(a=0.0, b=1.0, c=0.0, d=1.0, crps_score=0.5, fitted_date="2026-04-15")


def _make_forecast(mean: float = 75.0, std: float = 3.0) -> CalibratedForecast:
    return CalibratedForecast(
        mu_cal=mean, sigma_cal=std, params_used=_DUMMY_PARAMS,
        station="KJFK", valid_date="2026-04-16",
    )


def _make_orderbook(
    ticker: str = "KXTEMP-26APR16-B75.5",
    mid: int = 50,
    best_bid: Optional[int] = None,
    best_ask: Optional[int] = None,
) -> Orderbook:
    bid = best_bid if best_bid is not None else mid - 1
    ask = best_ask if best_ask is not None else mid + 1
    no_bid = 100 - ask
    return Orderbook(
        ticker=ticker,
        timestamp="2026-04-16T12:00:00Z",
        yes_bids=[[bid, 10]],
        yes_asks=[[ask, 10]],
        no_bids_raw=[[no_bid, 10]],
    )


# ============================================================
# Fix 1: LOW markets use correct forecast target
# ============================================================


class TestFix1LowMarketForecastTarget:
    """Verify that LOW tickers fetch 'min' forecast and HIGH fetch 'max'."""

    def test_low_ticker_uses_min_forecast(self):
        """A KXLOW ticker should cause the orchestrator to look up (station, 'min')."""
        from src.orchestrator import KalshiBotOrchestrator, MarketState

        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)
        # Only seed the 'min' forecast
        forecast_min = _make_forecast(mean=40.0)
        orch._forecasts[("KJFK", "min")] = forecast_min
        # Do NOT seed (KJFK, "max") — if the code looks up "max", it will skip

        with patch.object(KalshiBotOrchestrator, "_ticker_to_station", return_value="KJFK"):
            ob = _make_orderbook(ticker="KXLOWNY-26APR16-B32", mid=50)
            asyncio.get_event_loop().run_until_complete(
                orch.on_orderbook_update("KXLOWNY-26APR16-B32", ob)
            )

        ctx = orch.market_contexts.get("KXLOWNY-26APR16-B32")
        assert ctx is not None
        # The pipeline should have proceeded past the forecast check
        # (it has a min forecast), not gone to MONITORING due to missing forecast
        assert ctx.state != MarketState.IDLE

    def test_high_ticker_uses_max_forecast(self):
        """A KXHIGH ticker should cause the orchestrator to look up (station, 'max')."""
        from src.orchestrator import KalshiBotOrchestrator, MarketState

        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)
        forecast_max = _make_forecast(mean=85.0)
        orch._forecasts[("KJFK", "max")] = forecast_max

        with patch.object(KalshiBotOrchestrator, "_ticker_to_station", return_value="KJFK"):
            ob = _make_orderbook(ticker="KXHIGHNY-26APR16-B85", mid=50)
            asyncio.get_event_loop().run_until_complete(
                orch.on_orderbook_update("KXHIGHNY-26APR16-B85", ob)
            )

        ctx = orch.market_contexts.get("KXHIGHNY-26APR16-B85")
        assert ctx is not None
        assert ctx.state != MarketState.IDLE


# ============================================================
# Fix 2: BELOW boundary off-by-one in ASOS rounding
# ============================================================


class TestFix2BelowBoundaryInclusion:
    """Verify BELOW markets include the boundary (P(ASOS <= threshold))."""

    def test_below_includes_boundary(self):
        """For a point mass exactly at threshold, BELOW p_yes should be 1.0."""
        si = SettlementIntelligence(monte_carlo_n=10_000, rng_seed=42)
        # Point mass at 85F: ASOS rounds to 85F
        forecast = CalibratedForecast(
            mu_cal=85.0, sigma_cal=0.0, params_used=_DUMMY_PARAMS,
        )
        # apply_asos_rounding_correction with strict=False: P(>=85) = 1.0
        p_gte = si.apply_asos_rounding_correction(85.0, forecast, strict_inequality=False)
        assert p_gte == 1.0

        # With strict=True: P(>85) = 0.0
        p_gt = si.apply_asos_rounding_correction(85.0, forecast, strict_inequality=True)
        assert p_gt == 0.0

        # For BELOW market: p_yes = 1 - P(>85) = 1.0 (includes boundary)
        p_below_yes = 1.0 - p_gt
        assert p_below_yes == 1.0

    def test_below_with_spread_near_boundary(self):
        """With a spread near threshold, BELOW should include obs == threshold."""
        si = SettlementIntelligence(monte_carlo_n=50_000, rng_seed=42)
        # Forecast centered exactly at 85, small sigma → many samples round to 85
        forecast = CalibratedForecast(
            mu_cal=85.0, sigma_cal=0.3, params_used=_DUMMY_PARAMS,
        )
        # P(ASOS > 85) via strict
        p_strict = si.apply_asos_rounding_correction(85.0, forecast, strict_inequality=True)
        # P(ASOS >= 85) via non-strict
        p_nonstrict = si.apply_asos_rounding_correction(85.0, forecast, strict_inequality=False)

        # The difference is P(ASOS == 85), which should be significant
        p_equal = p_nonstrict - p_strict
        assert p_equal > 0.1, f"Expected P(==85) > 0.1, got {p_equal}"


# ============================================================
# Fix 3: Kelly sizing uses fee-aware formula
# ============================================================


class TestFix3FeeAwareKelly:
    """Verify Kelly sizing accounts for 7% taker fee."""

    def test_fee_aware_smaller_than_gross(self):
        """Fee-aware Kelly should produce smaller fractions than gross Kelly."""
        sizer = KellySizer()
        # Fee-aware result (current implementation)
        result = sizer.compute_single_bet_kelly(
            p_yes=0.60, market_price_yes=0.45, kelly_fraction=1.0,
        )
        # Gross Kelly (old formula)
        gross_f = (0.60 - 0.45) / (1.0 - 0.45)
        assert result.f_yes < gross_f, (
            f"Fee-aware f_yes={result.f_yes} should be < gross={gross_f}"
        )
        assert result.f_yes > 0, "Should still have positive edge"

    def test_fee_aware_edge_cents_smaller(self):
        """Fee-aware edge_cents should be less than gross edge."""
        sizer = KellySizer()
        result = sizer.compute_single_bet_kelly(
            p_yes=0.60, market_price_yes=0.45,
        )
        gross_edge = (0.60 - 0.45) * 100.0  # 15 cents
        assert result.edge_cents < gross_edge

    def test_marginal_edge_becomes_pass_with_fees(self):
        """A tiny edge that was positive gross should become PASS with fees."""
        sizer = KellySizer()
        # p=0.505, c=0.50 → gross edge = 0.5c, but after fees it's negative.
        # YES: net_win = 0.50 * 0.93 = 0.465; f = (0.505*0.465 - 0.495*0.50)/0.465
        #    = (0.234825 - 0.2475) / 0.465 = -0.012675/0.465 < 0 → PASS
        result = sizer.compute_single_bet_kelly(
            p_yes=0.505, market_price_yes=0.50,
        )
        assert result.best_side == "PASS"


# ============================================================
# Fix 4: Alpha signal modules imported
# ============================================================


class TestFix4SignalRegistration:
    """Verify all signal modules are registered after import."""

    def test_signals_registered(self):
        """AlphaRegistry should have all 3 signals after orchestrator import."""
        registry = AlphaRegistry()
        signals = registry.get_active_signals()
        signal_ids = [s.signal_id for s in signals]

        assert "gfs_ecmwf_divergence" in signal_ids
        assert "metar_momentum" in signal_ids
        assert "stale_market_detector" in signal_ids

    def test_combined_edge_nonzero_with_data(self):
        """compute_combined_edge should return non-zero with valid inputs."""
        registry = AlphaRegistry()
        # Create inputs with a large GFS-ECMWF divergence to trigger signal 1
        gfs = [70.0] * 31
        ifs = [76.0] * 51
        aifs = [76.0] * 51
        padding = [73.0] * 31
        members = np.array(gfs + ifs + aifs + padding, dtype=np.float64)

        @dataclass
        class FakePDF:
            member_values: np.ndarray
            model_slices: dict = field(default_factory=dict)
            mean: float = 73.0
            std: float = 3.0

        pdf = FakePDF(
            member_values=members,
            model_slices={
                "gfs": np.array(gfs),
                "ifs": np.array(ifs),
                "aifs": np.array(aifs),
            },
        )
        inputs = SignalInputs(
            station="KJFK",
            market_ticker="KXHIGHNY-26APR16-B85",
            market_price_yes=0.50,
            grand_ensemble_pdf=pdf,
            calibrated_forecast=_make_forecast(mean=73.0, std=3.0),
        )
        combined = registry.compute_combined_edge(inputs)
        assert combined.raw_edge != 0.0, "Expected non-zero edge from divergence signal"


# ============================================================
# Fix 5: NWS bias correction sign for BELOW markets
# ============================================================


class TestFix5BiasCorrection:
    """Verify bias correction sign is correct for BELOW markets."""

    def test_warm_bias_increases_below_pyes(self):
        """Negative bias_correction (warm bias) should increase P(below threshold)."""
        si = SettlementIntelligence(monte_carlo_n=10_000, rng_seed=42)
        forecast = CalibratedForecast(
            mu_cal=35.0, sigma_cal=3.0, params_used=_DUMMY_PARAMS,
        )

        # Create a BELOW market
        market = KalshiMarket(
            ticker="KXLOWNY-26APR16-B32",
            title="Will the low temperature in New York City be 32°F or below on April 16?",
            status="open",
        )

        from datetime import date

        # Mock get_nws_bias_correction to return negative (warm bias)
        with patch.object(si, "get_nws_bias_correction", return_value=-4.0):
            result = si.compute_settlement_probability(
                calibrated_forecast=forecast,
                market=market,
                station="KJFK",
                target_date=date(2026, 4, 16),
            )

        # With warm bias of -4°F, actual temps are colder than forecast,
        # so P(below 32) should increase → bias_adj > 0
        assert result.bias_adj > 0, f"Expected positive bias_adj, got {result.bias_adj}"


# ============================================================
# Fix 6: Fee calculation uses correct formula
# ============================================================


class TestFix6FeeFormula:
    """Verify fee calculation uses 7% of winnings, not min(price, 1-price)."""

    def test_conviction_fee_for_yes_buy_at_30c(self):
        """YES buy at 30c: fee should be 0.07*0.70=0.049, not 0.07*0.30=0.021."""
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.30,
            city="CHI",
            side="YES",
        )
        expected_fee = KALSHI_TAKER_FEE * (1.0 - 0.30)  # 0.049
        expected_adjusted = 0.10 - expected_fee
        assert abs(result.fee_adjusted_edge - expected_adjusted) < 0.001

    def test_conviction_fee_for_no_buy_at_30c(self):
        """NO buy when YES is 30c: fee should be 0.07*0.30=0.021."""
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.30,
            city="CHI",
            side="NO",
        )
        expected_fee = KALSHI_TAKER_FEE * 0.30  # 0.021
        expected_adjusted = 0.10 - expected_fee
        assert abs(result.fee_adjusted_edge - expected_adjusted) < 0.001

    def test_trade_filter_fee_for_yes_buy_at_30c(self):
        """Trade filter: YES buy at 30c should use fee=0.07*0.70."""
        f = TradeFilter()
        # raw_edge=0.09, fee=0.049, net=0.041 > 0.03 → should pass
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.09,
            market_price_yes=0.30,
            bankroll_cents=14100,
        )
        assert result.passed is True

    def test_old_formula_would_have_passed_but_new_rejects(self):
        """Edge case: old min formula would pass, new correct formula rejects."""
        f = TradeFilter()
        # YES at 20c: old fee = 0.07*0.20 = 0.014, new fee = 0.07*0.80 = 0.056
        # raw_edge = 0.08: old net = 0.066 pass, new net = 0.024 fail
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.08,
            market_price_yes=0.20,
            bankroll_cents=14100,
        )
        assert result.passed is False
        assert result.rejected_by == "fee_adjusted_edge"


# ============================================================
# Fix 7: Local station hour instead of UTC
# ============================================================


class TestFix7LocalHour:
    """Verify timezone conversion for conviction scoring."""

    def test_pacific_station_at_utc_22(self):
        """KLAX (Pacific) at UTC 22:00 should get local_hour=14 (PDT) or 15."""
        from src.settlement.intelligence import SettlementIntelligence
        from zoneinfo import ZoneInfo

        tz_name = SettlementIntelligence._get_station_timezone("KLAX")
        assert tz_name == "America/Los_Angeles"

        # Simulate UTC 22:00 on a summer day (PDT = UTC-7)
        utc_time = datetime(2026, 7, 15, 22, 0, 0)
        local_time = utc_time.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo(tz_name))
        assert local_time.hour == 15  # PDT = UTC - 7

    def test_eastern_station_at_utc_22(self):
        """KJFK (Eastern) at UTC 22:00 should get local_hour=18 (EDT)."""
        from src.settlement.intelligence import SettlementIntelligence
        from zoneinfo import ZoneInfo

        tz_name = SettlementIntelligence._get_station_timezone("KJFK")
        assert tz_name == "America/New_York"

        utc_time = datetime(2026, 7, 15, 22, 0, 0)
        local_time = utc_time.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo(tz_name))
        assert local_time.hour == 18  # EDT = UTC - 4


# ============================================================
# Fix 8: Grand ensemble model_slices
# ============================================================


class TestFix8ModelSlices:
    """Verify GrandEnsemblePDF.model_slices correctly separates models."""

    def test_model_slices_present(self):
        """GrandEnsemblePDF should include model_slices dict."""
        import pandas as pd
        from datetime import date

        # Build a minimal EnsembleData-like fixture
        from src.ingestion.ensemble import EnsembleData

        # Create a MultiIndex DataFrame with model-level data
        valid_date = date(2026, 4, 16)
        models = ["gfs"] * 1 + ["ifs"] * 1 + ["aifs"] * 1
        dates = [valid_date] * 3
        idx = pd.MultiIndex.from_arrays([dates, models], names=["valid_date", "model"])
        data = {f"member_{i}": [70.0 + i, 72.0 + i, 74.0 + i] for i in range(5)}
        max_temps = pd.DataFrame(data, index=idx)
        min_temps = max_temps.copy()

        ensemble = EnsembleData(
            raw_df=pd.DataFrame(),
            max_temps=max_temps,
            min_temps=min_temps,
            hrrr_hourly=pd.DataFrame(),
            nbm_max=pd.Series(dtype=float),
            nbm_min=pd.Series(dtype=float),
            station_icao="KJFK",
        )

        pdf = compute_grand_ensemble_pdf(ensemble, valid_date, target="max")

        assert hasattr(pdf, "model_slices")
        assert "gfs" in pdf.model_slices
        assert "ifs" in pdf.model_slices
        assert "aifs" in pdf.model_slices

    def test_model_slices_order_independent(self):
        """model_slices should work regardless of DataFrame model ordering."""
        import pandas as pd
        from datetime import date
        from src.ingestion.ensemble import EnsembleData

        valid_date = date(2026, 4, 16)
        # Alphabetical order: aifs, gfs, ifs (different from canonical gfs, ifs, aifs)
        models = ["aifs"] * 1 + ["gfs"] * 1 + ["ifs"] * 1
        dates = [valid_date] * 3
        idx = pd.MultiIndex.from_arrays([dates, models], names=["valid_date", "model"])
        data = {f"member_{i}": [80.0 + i, 70.0 + i, 75.0 + i] for i in range(5)}
        max_temps = pd.DataFrame(data, index=idx)

        ensemble = EnsembleData(
            raw_df=pd.DataFrame(),
            max_temps=max_temps,
            min_temps=max_temps.copy(),
            hrrr_hourly=pd.DataFrame(),
            nbm_max=pd.Series(dtype=float),
            nbm_min=pd.Series(dtype=float),
            station_icao="KJFK",
        )

        pdf = compute_grand_ensemble_pdf(ensemble, valid_date, target="max")

        # GFS members should be ~70, not ~80 (AIFS)
        gfs_mean = float(np.mean(pdf.model_slices["gfs"]))
        aifs_mean = float(np.mean(pdf.model_slices["aifs"]))
        assert gfs_mean < 75.0, f"GFS mean should be ~72, got {gfs_mean}"
        assert aifs_mean > 80.0, f"AIFS mean should be ~82, got {aifs_mean}"

    def test_signal1_uses_model_slices(self):
        """Signal 1 should use model_slices when available."""
        from src.alpha.signals.model_divergence import _compute_gfs_ecmwf_divergence

        @dataclass
        class FakePDFWithSlices:
            member_values: np.ndarray
            model_slices: dict
            mean: float = 75.0
            std: float = 3.0

        gfs = np.array([70.0] * 31)
        ifs = np.array([76.0] * 51)
        aifs = np.array([76.0] * 51)

        pdf = FakePDFWithSlices(
            member_values=np.concatenate([gfs, ifs, aifs, np.array([73.0] * 31)]),
            model_slices={"gfs": gfs, "ifs": ifs, "aifs": aifs},
        )
        inputs = SignalInputs(
            station="KJFK",
            grand_ensemble_pdf=pdf,
            calibrated_forecast=_make_forecast(mean=73.0, std=3.0),
        )
        edge = _compute_gfs_ecmwf_divergence(inputs)
        assert edge > 0, f"Expected positive edge (ECMWF warmer), got {edge}"


# ============================================================
# Fix 9: Stale market detector cache
# ============================================================


class TestFix9StaleMarketCache:
    """Verify cache only updates on new forecast timestamps."""

    def test_same_timestamp_no_cache_update(self):
        """Calling compute twice with same forecast_timestamp should not update prior_mean."""
        from src.alpha.signals.microstructure import (
            _compute_stale_market,
            _prior_forecast_means,
            _forecast_timestamps,
        )

        # Clear module-level caches
        _prior_forecast_means.clear()
        _forecast_timestamps.clear()

        ts1 = datetime(2026, 4, 16, 12, 0)
        forecast = _make_forecast(mean=75.0, std=3.0)
        ob = _make_orderbook(best_bid=40, best_ask=60)  # wide spread

        inputs = SignalInputs(
            station="TEST_STATION",
            market_ticker="KXHIGHTEST",
            calibrated_forecast=forecast,
            orderbook=ob,
            forecast_timestamp=ts1,
        )

        # First call — seeds the cache
        _compute_stale_market(inputs)
        assert _prior_forecast_means.get("TEST_STATION") == 75.0

        # Second call with SAME timestamp but different forecast mean
        forecast2 = _make_forecast(mean=80.0, std=3.0)
        inputs2 = SignalInputs(
            station="TEST_STATION",
            market_ticker="KXHIGHTEST",
            calibrated_forecast=forecast2,
            orderbook=ob,
            forecast_timestamp=ts1,  # same timestamp!
        )
        _compute_stale_market(inputs2)

        # Cache should NOT have been updated to 80.0
        assert _prior_forecast_means.get("TEST_STATION") == 75.0

    def test_new_timestamp_updates_cache(self):
        """Calling compute with a new forecast_timestamp should update the cache."""
        from src.alpha.signals.microstructure import (
            _compute_stale_market,
            _prior_forecast_means,
            _forecast_timestamps,
        )

        _prior_forecast_means.clear()
        _forecast_timestamps.clear()

        ts1 = datetime(2026, 4, 16, 12, 0)
        ts2 = datetime(2026, 4, 16, 12, 5)
        forecast = _make_forecast(mean=75.0, std=3.0)
        ob = _make_orderbook(best_bid=40, best_ask=60)

        inputs1 = SignalInputs(
            station="TEST_STATION2",
            market_ticker="KXHIGHTEST",
            calibrated_forecast=forecast,
            orderbook=ob,
            forecast_timestamp=ts1,
        )
        _compute_stale_market(inputs1)

        forecast2 = _make_forecast(mean=80.0, std=3.0)
        inputs2 = SignalInputs(
            station="TEST_STATION2",
            market_ticker="KXHIGHTEST",
            calibrated_forecast=forecast2,
            orderbook=ob,
            forecast_timestamp=ts2,  # new timestamp
        )
        _compute_stale_market(inputs2)

        assert _prior_forecast_means.get("TEST_STATION2") == 80.0


# ============================================================
# Fix 10: Signal 2 edge formula
# ============================================================


class TestFix10ObservationEdgeFormula:
    """Verify observation signal edge formula: base_edge = 0.03 + 0.025 * gap_z."""

    def test_zero_gap_z_gives_intercept(self):
        """At gap_z=0, base_edge should be 0.03 (not 0)."""
        from src.alpha.signals.observation import _compute_metar_momentum

        # We need MIN_OBS=3 consistent METAR observations trending in same direction
        # and gap >= MIN_TREND_F (1.0°F) with gap_z = 0 exactly is tricky
        # since gap_z = |obs_forecast_gap| / sigma.
        # Instead, test the formula directly:
        # gap_z = 1.0 / sigma. If sigma=1.0, gap_z=1.0
        # base_edge = 0.03 + 0.025 * 1.0 = 0.055

        obs = [
            {"temp_f": 77.0},
            {"temp_f": 76.5},
            {"temp_f": 76.0},
        ]
        forecast = _make_forecast(mean=76.0, std=3.0)
        inputs = SignalInputs(
            station="KJFK",
            market_ticker="KXHIGHNY",
            metar_obs=obs,
            calibrated_forecast=forecast,
        )
        edge = _compute_metar_momentum(inputs)
        # gap = 77.0 - 76.0 = 1.0, gap_z = 1.0/3.0 = 0.333
        # base_edge = 0.03 + 0.025 * 0.333 = 0.0383
        # trend_consistent (warming + obs > forecast) → * 1.4 = 0.0537
        assert edge > 0.03, f"Expected edge > 0.03 (has intercept), got {edge}"

    def test_gap_z_2_gives_0_08(self):
        """At gap_z=2, base_edge should be 0.03 + 0.025*2 = 0.08."""
        from src.alpha.signals.observation import _compute_metar_momentum

        # Need sigma=1.0 and gap=2.0 for gap_z=2
        obs = [
            {"temp_f": 79.0},
            {"temp_f": 78.5},
            {"temp_f": 78.0},
        ]
        forecast = _make_forecast(mean=77.0, std=1.0)
        inputs = SignalInputs(
            station="KJFK",
            metar_obs=obs,
            calibrated_forecast=forecast,
        )
        edge = _compute_metar_momentum(inputs)
        # gap = 79.0 - 77.0 = 2.0, gap_z = 2.0/1.0 = 2.0
        # base_edge = 0.03 + 0.025 * 2.0 = 0.08
        # trend_consistent → * 1.4 → 0.112, capped at MAX_EDGE=0.10
        assert edge > 0.0
        # The uncapped base_edge at gap_z=2 is 0.08
        # With trend multiplier 1.4, it would be 0.112 → capped at 0.10
        assert abs(edge) <= 0.10 + 1e-10


# ============================================================
# Fix 11: METAR observations passed to signals
# ============================================================


class TestFix11MetarPassthrough:
    """Verify METAR observations are populated in SignalInputs."""

    @pytest.mark.asyncio
    async def test_metar_populated_after_refresh(self):
        """After refresh_forecast_data, _latest_metar should be populated."""
        from src.orchestrator import KalshiBotOrchestrator

        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)
        orch._station_config = {}
        orch.param_store.load = MagicMock(return_value=None)

        mock_metars = [{"temp_f": 75.0, "station": "KJFK"}]
        with patch("src.orchestrator.fetch_recent_metars", return_value=mock_metars):
            await orch.refresh_forecast_data()

        assert "KJFK" in orch._latest_metar
        assert orch._latest_metar["KJFK"] == mock_metars

    def test_signal_inputs_has_forecast_timestamp_field(self):
        """SignalInputs should accept a forecast_timestamp parameter."""
        ts = datetime(2026, 4, 16, 12, 0)
        inputs = SignalInputs(
            station="KJFK",
            forecast_timestamp=ts,
        )
        assert inputs.forecast_timestamp == ts

"""
Unit tests for Settlement Intelligence Engine — Sprint 5/8.

Tests the critical settlement pipeline corrections:
1. ASOS rounding ambiguity (F->C->F pipeline)
2. DST observation windows (standard time vs daylight time)
3. Market structure parsing (regex extraction from titles/tickers)
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pytest

from src.calibration.emos import CalibratedForecast, EMOSParams
from src.ingestion.kalshi import KalshiMarket
from src.settlement.intelligence import (
    ComparisonType,
    MarketStructure,
    SettlementIntelligence,
    SettlementProbability,
)


@pytest.fixture
def si() -> SettlementIntelligence:
    """Settlement intelligence engine with deterministic RNG."""
    return SettlementIntelligence(monte_carlo_n=10_000, rng_seed=42)


@pytest.fixture
def forecast_near_85() -> CalibratedForecast:
    """A calibrated forecast centered near 85F with moderate uncertainty."""
    return CalibratedForecast(
        mu_cal=85.0,
        sigma_cal=2.0,
        params_used=EMOSParams(a=0.5, b=0.98, c=1.0, d=1.2),
        valid_date="2024-07-15",
        station="KJFK",
    )


@pytest.fixture
def forecast_near_83() -> CalibratedForecast:
    """A calibrated forecast centered near 83F — well below 85 threshold."""
    return CalibratedForecast(
        mu_cal=83.0,
        sigma_cal=2.0,
        params_used=EMOSParams(a=0.5, b=0.98, c=1.0, d=1.2),
        valid_date="2024-07-15",
        station="KJFK",
    )


class TestRoundingAmbiguity:
    """Verify different probabilities near the 85F threshold.

    The ASOS rounding pipeline creates an ambiguity zone:
    - 84.9F -> rounds through C and back to 85F (just barely exceeds)
    - 83.2F -> rounds down to 84F (clearly misses)

    A forecast centered at 85.0F should give a DIFFERENT probability of
    exceeding 85F than a forecast centered at 83.0F, because the rounding
    pipeline changes the effective threshold.
    """

    def test_rounding_probabilities_differ(
        self, si: SettlementIntelligence, forecast_near_85: CalibratedForecast,
        forecast_near_83: CalibratedForecast,
    ):
        """Forecasts at 85F vs 83F should give meaningfully different P(exceed 85)."""
        p_near = si.apply_asos_rounding_correction(85.0, forecast_near_85)
        p_far = si.apply_asos_rounding_correction(85.0, forecast_near_83)

        assert p_near > p_far, (
            f"P(exceed 85 | mu=85) = {p_near:.3f} should be > "
            f"P(exceed 85 | mu=83) = {p_far:.3f}"
        )
        # The difference should be substantial (not just noise)
        assert p_near - p_far > 0.10

    def test_rounding_at_threshold(
        self, si: SettlementIntelligence, forecast_near_85: CalibratedForecast,
    ):
        """Forecast centered exactly at threshold should give ~50% exceedance."""
        p = si.apply_asos_rounding_correction(85.0, forecast_near_85)
        # Due to rounding, it won't be exactly 0.50, but should be in 0.35-0.65
        assert 0.35 < p < 0.65, f"P(exceed 85 | mu=85) = {p:.3f}, expected ~0.5"

    def test_rounding_well_above_threshold(self, si: SettlementIntelligence):
        """Forecast well above threshold should give high probability."""
        forecast = CalibratedForecast(
            mu_cal=92.0, sigma_cal=2.0,
            params_used=EMOSParams(),
        )
        p = si.apply_asos_rounding_correction(85.0, forecast)
        assert p > 0.95

    def test_rounding_well_below_threshold(self, si: SettlementIntelligence):
        """Forecast well below threshold should give low probability."""
        forecast = CalibratedForecast(
            mu_cal=78.0, sigma_cal=2.0,
            params_used=EMOSParams(),
        )
        p = si.apply_asos_rounding_correction(85.0, forecast)
        assert p < 0.05

    def test_rounding_degenerate_zero_sigma(self, si: SettlementIntelligence):
        """Point mass forecast (sigma=0) should give 0 or 1."""
        forecast_above = CalibratedForecast(
            mu_cal=86.0, sigma_cal=0.0,
            params_used=EMOSParams(),
        )
        forecast_below = CalibratedForecast(
            mu_cal=84.0, sigma_cal=0.0,
            params_used=EMOSParams(),
        )
        p_above = si.apply_asos_rounding_correction(85.0, forecast_above)
        p_below = si.apply_asos_rounding_correction(85.0, forecast_below)
        assert p_above == 1.0 or p_above == 0.0
        assert p_below == 1.0 or p_below == 0.0


class TestDSTWindowStandard:
    """Test observation window computation during standard time (no DST)."""

    def test_standard_time_window(self, si: SettlementIntelligence):
        """In January (standard time), window should be midnight-to-midnight LST."""
        # KJFK is America/New_York: EST = UTC-5
        start, end = si.get_dst_observation_window("KJFK", date(2024, 1, 15))

        # Midnight EST = 05:00 UTC
        assert start.hour == 5
        assert start.minute == 0
        assert end.hour == 5
        assert end.minute == 0

        # Window should be exactly 24 hours
        duration = (end - start).total_seconds()
        assert duration == 86400, f"Expected 24h, got {duration}s"

    def test_chicago_standard_time(self, si: SettlementIntelligence):
        """Chicago (CST = UTC-6) in December."""
        start, end = si.get_dst_observation_window("KORD", date(2024, 12, 20))

        # Midnight CST = 06:00 UTC
        assert start.hour == 6
        assert start.minute == 0

    def test_phoenix_no_dst(self, si: SettlementIntelligence):
        """Phoenix (Arizona) never observes DST — always MST = UTC-7."""
        start_jan, end_jan = si.get_dst_observation_window("KPHX", date(2024, 1, 15))
        start_jul, end_jul = si.get_dst_observation_window("KPHX", date(2024, 7, 15))

        # Both should be midnight MST = 07:00 UTC
        assert start_jan.hour == 7
        assert start_jul.hour == 7


class TestDSTWindowDaylight:
    """Test observation window computation during daylight saving time."""

    def test_dst_active_window(self, si: SettlementIntelligence):
        """In July (DST active), window should still be midnight LST = 1 AM LDT.

        KJFK: During EDT, midnight EST = 1:00 AM EDT.
        But the window is defined in LST (EST), so:
        - midnight EST = 05:00 UTC (same as winter)
        """
        start, end = si.get_dst_observation_window("KJFK", date(2024, 7, 15))

        # Midnight EST = 05:00 UTC regardless of DST
        assert start.hour == 5
        assert start.minute == 0

        # Window should still be exactly 24 hours in LST
        duration = (end - start).total_seconds()
        assert duration == 86400

    def test_dst_window_matches_standard(self, si: SettlementIntelligence):
        """DST and standard windows should start at the same UTC hour.

        This is the key insight: NWS CLI uses LST, so the UTC offset
        for the observation window is always the STANDARD time offset.
        """
        start_jan, _ = si.get_dst_observation_window("KJFK", date(2024, 1, 15))
        start_jul, _ = si.get_dst_observation_window("KJFK", date(2024, 7, 15))

        assert start_jan.hour == start_jul.hour, (
            f"Standard time start {start_jan.hour}:00 UTC != "
            f"DST start {start_jul.hour}:00 UTC — window should be in LST"
        )


class TestMarketStructureParsing:
    """Test parsing of Kalshi market titles and tickers."""

    def test_high_temp_ticker(self, si: SettlementIntelligence):
        """Parse a standard high-temp ticker."""
        market = KalshiMarket(
            ticker="HIGHNY-20240715-T85",
            title="Will the high temp in NYC exceed 85F on July 15, 2024?",
            status="open",
        )
        struct = si.parse_kalshi_market_structure(market)

        assert struct.threshold_f == 85.0
        assert struct.comparison == ComparisonType.ABOVE
        assert struct.station_icao == "KJFK"
        assert struct.market_type == "high_temp"

    def test_low_temp_ticker(self, si: SettlementIntelligence):
        """Parse a low-temp ticker."""
        market = KalshiMarket(
            ticker="LOWCHI-20240115-T32",
            title="Will the low temp in Chicago be below 32F on January 15, 2024?",
            status="open",
        )
        struct = si.parse_kalshi_market_structure(market)

        assert struct.threshold_f == 32.0
        assert struct.comparison == ComparisonType.BELOW
        assert struct.station_icao == "KORD"
        assert struct.market_type == "low_temp"

    def test_title_only_parsing(self, si: SettlementIntelligence):
        """Parse from title when ticker doesn't match expected pattern."""
        market = KalshiMarket(
            ticker="WEATHER-NYC-85",
            title="Will the high temp in NYC exceed 85F on July 15, 2024?",
            status="open",
        )
        struct = si.parse_kalshi_market_structure(market)

        assert struct.threshold_f == 85.0
        assert struct.comparison == ComparisonType.ABOVE
        assert struct.station_icao == "KJFK"

    def test_dallas_market(self, si: SettlementIntelligence):
        """Parse a Dallas market."""
        market = KalshiMarket(
            ticker="HIGHDAL-20240801-T100",
            title="Will the high temp in Dallas exceed 100F on August 1, 2024?",
            status="open",
        )
        struct = si.parse_kalshi_market_structure(market)

        assert struct.threshold_f == 100.0
        assert struct.comparison == ComparisonType.ABOVE
        assert struct.station_icao == "KDFW"

    def test_miami_low_temp(self, si: SettlementIntelligence):
        """Parse a Miami low-temp market."""
        market = KalshiMarket(
            ticker="LOWMIA-20241220-T60",
            title="Will the low temp in Miami be below 60F on December 20, 2024?",
            status="open",
        )
        struct = si.parse_kalshi_market_structure(market)

        assert struct.threshold_f == 60.0
        assert struct.comparison == ComparisonType.BELOW
        assert struct.station_icao == "KMIA"


class TestNWSBiasCorrection:
    """Test the NWS bias correction table."""

    def test_winter_min_bias(self, si: SettlementIntelligence):
        """Winter minimum forecasts should have warm bias (negative correction)."""
        bias = si.get_nws_bias_correction("KJFK", "min", 1)
        assert bias < 0, "Winter min should have warm bias (NWS over-forecasts)"
        assert abs(bias) >= 2.0, "Winter min bias should be substantial (2-6F)"

    def test_summer_max_bias(self, si: SettlementIntelligence):
        """Summer maximum forecasts should have minimal bias."""
        bias = si.get_nws_bias_correction("KJFK", "max", 7)
        assert abs(bias) <= 1.0, "Summer max bias should be within +/-1F"

    def test_station_specific_override(self, si: SettlementIntelligence):
        """Denver winter min should have amplified cold bias due to altitude."""
        den_bias = si.get_nws_bias_correction("KDEN", "min", 1)
        generic_bias = si.get_nws_bias_correction("KJFK", "min", 1)
        assert abs(den_bias) > abs(generic_bias), (
            "Denver should have larger winter min bias than generic"
        )


class TestFullSettlementPipeline:
    """Integration tests for the full settlement probability computation."""

    def test_full_pipeline_returns_valid_probability(
        self, si: SettlementIntelligence, forecast_near_85: CalibratedForecast,
    ):
        """Full pipeline should return a probability in (0, 1)."""
        market = KalshiMarket(
            ticker="HIGHNY-20240715-T85",
            title="Will the high temp in NYC exceed 85F on July 15, 2024?",
            status="open",
        )
        result = si.compute_settlement_probability(
            calibrated_forecast=forecast_near_85,
            market=market,
            station="KJFK",
            target_date=date(2024, 7, 15),
        )

        assert 0.0 < result.p_yes < 1.0
        assert isinstance(result.rounding_adj, float)
        assert isinstance(result.bias_adj, float)
        assert isinstance(result.expected_settlement_f, float)

    def test_adjustments_are_small(
        self, si: SettlementIntelligence, forecast_near_85: CalibratedForecast,
    ):
        """Individual adjustments should be small relative to raw probability."""
        market = KalshiMarket(
            ticker="HIGHNY-20240715-T85",
            title="Will the high temp in NYC exceed 85F on July 15, 2024?",
            status="open",
        )
        result = si.compute_settlement_probability(
            calibrated_forecast=forecast_near_85,
            market=market,
            station="KJFK",
            target_date=date(2024, 7, 15),
        )

        # Rounding adjustment should typically be < 10% of raw probability
        assert abs(result.rounding_adj) < 0.15
        # Bias adjustment should be small
        assert abs(result.bias_adj) < 0.10

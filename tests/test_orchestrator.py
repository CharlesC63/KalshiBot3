"""
Unit tests for the orchestrator integration.

Tests station config loading, forecast refresh pipeline,
decision pipeline, and exit signal logic.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.orchestrator import KalshiBotOrchestrator, MarketState, ExitDecision
from src.calibration.emos import CalibratedForecast, EMOSParams
from src.ingestion.kalshi import KalshiMarket, Orderbook, Position

_DUMMY_PARAMS = EMOSParams(a=0.0, b=1.0, c=0.0, d=1.0, crps_score=0.5, fitted_date="2026-04-15")


# --- Helpers ---


def _make_orderbook(ticker: str = "KXTEMP-B75", mid: int = 50) -> Orderbook:
    """Create a test orderbook with the desired mid price.

    yes_bids: YES-side bids (sorted descending).
    yes_asks: YES-side asks (sorted ascending), converted from NO bids.
    no_bids_raw: Raw NO bids for delta application.
    mid_price = (best_bid + best_ask) / 2.
    """
    yes_bid = mid - 1  # e.g. 49 for mid=50
    yes_ask = mid + 1  # e.g. 51 for mid=50
    no_bid = 100 - yes_ask  # e.g. 49 (raw NO bid that maps to YES ask 51)
    return Orderbook(
        ticker=ticker,
        timestamp="2026-04-16T12:00:00Z",
        yes_bids=[[yes_bid, 10]],
        yes_asks=[[yes_ask, 10]],
        no_bids_raw=[[no_bid, 10]],
    )


def _make_forecast(mean: float = 75.0, std: float = 3.0) -> CalibratedForecast:
    return CalibratedForecast(
        mu_cal=mean, sigma_cal=std, params_used=_DUMMY_PARAMS,
        station="KJFK", valid_date="2026-04-16",
    )


# ============================================================
# Station Config Loading
# ============================================================


class TestStationConfig:
    """Tests for _load_station_config()."""

    def test_returns_dict(self):
        """Station config should return a dict (may be empty if file not found)."""
        result = KalshiBotOrchestrator._load_station_config()
        assert isinstance(result, dict)

    def test_config_has_lat_lon_if_present(self):
        """If stations.yaml exists, entries should have lat/lon."""
        config = KalshiBotOrchestrator._load_station_config()
        if config:
            for station, data in config.items():
                assert "lat" in data, f"{station} missing lat"
                assert "lon" in data, f"{station} missing lon"


# ============================================================
# Forecast Refresh
# ============================================================


class TestForecastRefresh:
    """Tests for refresh_forecast_data()."""

    @pytest.mark.asyncio
    async def test_populates_forecasts_with_emos_fallback(self):
        """When fetch_ensemble is unavailable, EMOS fallback should populate forecasts."""
        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)

        # Mock param store to return valid params
        mock_params = EMOSParams(a=0.5, b=0.98, c=0.1, d=1.2, crps_score=0.6, fitted_date="2026-04-15")
        orch.param_store.load = MagicMock(return_value=mock_params)

        # Mock station config with no lat/lon so fetch_ensemble is skipped
        orch._station_config = {}

        await orch.refresh_forecast_data()

        # Should have forecasts for both max and min
        assert ("KJFK", "max") in orch._forecasts
        assert ("KJFK", "min") in orch._forecasts

    @pytest.mark.asyncio
    async def test_handles_missing_params(self):
        """Should not crash when no EMOS params are available."""
        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)
        orch.param_store.load = MagicMock(return_value=None)
        orch._station_config = {}

        await orch.refresh_forecast_data()

        # No crash, but no forecasts either
        assert ("KJFK", "max") not in orch._forecasts


# ============================================================
# Decision Pipeline (on_orderbook_update)
# ============================================================


class TestDecisionPipeline:
    """Tests for on_orderbook_update() decision pipeline."""

    @pytest.mark.asyncio
    async def test_skips_when_no_forecast(self):
        """Should skip analysis when no forecast is available for the station."""
        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)

        # Ensure no forecasts are cached
        orch._forecasts.clear()

        # Need to mock _ticker_to_station to return a station
        with patch.object(KalshiBotOrchestrator, "_ticker_to_station", return_value="KJFK"):
            ob = _make_orderbook(ticker="KXTEMP-B75")
            await orch.on_orderbook_update("KXTEMP-B75", ob)

        ctx = orch.market_contexts.get("KXTEMP-B75")
        assert ctx is not None
        assert ctx.state == MarketState.MONITORING

    @pytest.mark.asyncio
    async def test_runs_pipeline_with_forecast(self):
        """Decision pipeline should run without error when forecast exists."""
        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)

        # Seed a forecast
        forecast = _make_forecast()
        orch._forecasts[("KJFK", "max")] = forecast

        with patch.object(KalshiBotOrchestrator, "_ticker_to_station", return_value="KJFK"):
            ob = _make_orderbook(ticker="KXTEMP-B75")
            await orch.on_orderbook_update("KXTEMP-B75", ob)

        ctx = orch.market_contexts.get("KXTEMP-B75")
        assert ctx is not None
        # Should have moved past ANALYZING into either BETTING or MONITORING
        assert ctx.state in (MarketState.MONITORING, MarketState.BETTING)


# ============================================================
# Exit Signals
# ============================================================


class TestExitSignals:
    """Tests for compute_exit_signal()."""

    def test_edge_compression_triggers_exit(self):
        """Should exit when remaining edge < 1c."""
        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KJFK")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.last_settlement_prob = SettlementProbability(
            p_yes=0.50,  # exactly at mid → edge compressed
            p_yes_raw=0.50,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            avg_price_cents=45,
            unrealized_pnl_cents=25,
        )

        market = KalshiMarket(ticker="KXTEMP-B75", title="Test", status="open")
        result = orch.compute_exit_signal(position, market)
        assert result.should_exit is True
        assert "compressed" in result.reason.lower()

    def test_signal_flip_triggers_exit_yes(self):
        """Should exit a YES position when p_yes drops well below market."""
        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KJFK")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.last_settlement_prob = SettlementProbability(
            p_yes=0.40,  # 10pp below market mid of 0.50
            p_yes_raw=0.40,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            avg_price_cents=55,
            unrealized_pnl_cents=-25,
        )

        market = KalshiMarket(ticker="KXTEMP-B75", title="Test", status="open")
        result = orch.compute_exit_signal(position, market)
        assert result.should_exit is True
        assert "flipped" in result.reason.lower()

    def test_no_exit_when_edge_remains(self):
        """Should not exit when favorable edge persists."""
        orch = KalshiBotOrchestrator(stations=["KJFK"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KJFK")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.last_settlement_prob = SettlementProbability(
            p_yes=0.60,  # 10pp above market → good edge
            p_yes_raw=0.60,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            avg_price_cents=45,
            unrealized_pnl_cents=25,
        )

        market = KalshiMarket(ticker="KXTEMP-B75", title="Test", status="open")
        result = orch.compute_exit_signal(position, market)
        assert result.should_exit is False

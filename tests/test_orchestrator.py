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
        station="KNYC", valid_date="2026-04-16",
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
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        # Mock param store to return valid params
        mock_params = EMOSParams(a=0.5, b=0.98, c=0.1, d=1.2, crps_score=0.6, fitted_date="2026-04-15")
        orch.param_store.load = MagicMock(return_value=mock_params)

        # Mock station config with no lat/lon so fetch_ensemble is skipped
        orch._station_config = {}

        await orch.refresh_forecast_data()

        # Should have forecasts for both max and min
        assert ("KNYC", "max") in orch._forecasts
        assert ("KNYC", "min") in orch._forecasts

    @pytest.mark.asyncio
    async def test_handles_missing_params(self):
        """Should not crash when no EMOS params are available."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)
        orch.param_store.load = MagicMock(return_value=None)
        orch._station_config = {}

        await orch.refresh_forecast_data()

        # No crash, but no forecasts either
        assert ("KNYC", "max") not in orch._forecasts


# ============================================================
# Decision Pipeline (on_orderbook_update)
# ============================================================


class TestDecisionPipeline:
    """Tests for on_orderbook_update() decision pipeline."""

    @pytest.mark.asyncio
    async def test_skips_when_no_forecast(self):
        """Should skip analysis when no forecast is available for the station."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        # Ensure no forecasts are cached
        orch._forecasts.clear()

        # Need to mock _ticker_to_station to return a station
        with patch.object(KalshiBotOrchestrator, "_ticker_to_station", return_value="KNYC"):
            ob = _make_orderbook(ticker="KXTEMP-B75")
            await orch.on_orderbook_update("KXTEMP-B75", ob)

        ctx = orch.market_contexts.get("KXTEMP-B75")
        assert ctx is not None
        assert ctx.state == MarketState.MONITORING

    @pytest.mark.asyncio
    async def test_runs_pipeline_with_forecast(self):
        """Decision pipeline should run without error when forecast exists."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        # Seed a forecast
        forecast = _make_forecast()
        orch._forecasts[("KNYC", "max")] = forecast

        with patch.object(KalshiBotOrchestrator, "_ticker_to_station", return_value="KNYC"):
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
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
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
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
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
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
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

    def test_profit_taking_triggers_when_70pct_edge_captured(self):
        """Should exit when >70% of entry edge has been captured."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        # Entry edge was 0.10 (10c), remaining edge is 0.02 (2c) → 80% captured
        ctx.entry_edge = 0.10
        ctx.last_settlement_prob = SettlementProbability(
            p_yes=0.52,  # close to market mid of 0.50 → remaining edge is ~0.02
            p_yes_raw=0.52,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            avg_price_cents=40,
            unrealized_pnl_cents=50,
        )

        market = KalshiMarket(ticker="KXTEMP-B75", title="Test", status="open")
        result = orch.compute_exit_signal(position, market)
        assert result.should_exit is True
        assert "captured" in result.reason.lower()

    def test_profit_taking_does_not_trigger_when_edge_not_captured(self):
        """Should NOT exit when <70% of entry edge has been captured."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        # Entry edge was 0.10 (10c), remaining edge is 0.06 (6c) → only 40% captured
        ctx.entry_edge = 0.10
        ctx.last_settlement_prob = SettlementProbability(
            p_yes=0.56,  # remaining edge = |0.56 - 0.50| = 0.06
            p_yes_raw=0.56,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            avg_price_cents=40,
            unrealized_pnl_cents=30,
        )

        market = KalshiMarket(ticker="KXTEMP-B75", title="Test", status="open")
        result = orch.compute_exit_signal(position, market)
        # Should not exit on profit-taking since only 40% captured
        assert result.should_exit is False

    def test_profit_taking_skipped_without_entry_edge(self):
        """Profit-taking should be skipped when entry_edge is not set."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        from src.orchestrator import MarketContext
        from src.settlement.intelligence import SettlementProbability

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.entry_edge = None  # not set
        ctx.last_settlement_prob = SettlementProbability(
            p_yes=0.52,  # remaining edge ~2c
            p_yes_raw=0.52,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            avg_price_cents=40,
            unrealized_pnl_cents=50,
        )

        market = KalshiMarket(ticker="KXTEMP-B75", title="Test", status="open")
        result = orch.compute_exit_signal(position, market)
        # Should not trigger profit-taking (no entry_edge), and edge >1c so no compression exit
        assert result.should_exit is False


# ============================================================
# Execute Exit
# ============================================================


class TestExecuteExit:
    """Tests for _execute_exit() actually sending sell orders."""

    @pytest.mark.asyncio
    async def test_execute_exit_sends_sell_order_yes(self):
        """_execute_exit should call executor.sell_position for YES positions."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=False)

        from src.orchestrator import MarketContext

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            avg_price_cents=45,
        )
        ctx.entry_time = datetime.utcnow()
        ctx.entry_edge = 0.08
        orch.market_contexts["KXTEMP-B75"] = ctx

        decision = ExitDecision(
            should_exit=True,
            reason="Test exit",
            exit_price_cents=52,
        )

        # Mock the executor to verify sell is called
        orch.executor.sell_position = MagicMock(
            return_value=MagicMock(status="resting", error="")
        )

        # Mock get_positions to return the position (Fix 6 verifies position on API)
        api_pos = Position(ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45)
        with patch("src.orchestrator.get_positions", return_value=[api_pos]):
            await orch._execute_exit(ctx, decision)

        # Verify sell was called with correct args
        orch.executor.sell_position.assert_called_once_with(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            limit_price_cents=52,
        )
        # Position should be cleared
        assert ctx.position is None
        assert ctx.entry_time is None
        assert ctx.entry_edge is None
        assert ctx.state == MarketState.IDLE

    @pytest.mark.asyncio
    async def test_execute_exit_uses_orderbook_bid_when_no_exit_price(self):
        """Should use best_bid from orderbook when exit_price_cents is None."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=False)

        from src.orchestrator import MarketContext

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)  # best_bid=49
        ctx.position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=3,
            avg_price_cents=45,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        decision = ExitDecision(
            should_exit=True,
            reason="Edge compressed",
            exit_price_cents=None,  # No explicit price
        )

        orch.executor.sell_position = MagicMock(
            return_value=MagicMock(status="resting", error="")
        )

        # Mock get_positions to return the position (Fix 6 verifies position on API)
        api_pos = Position(ticker="KXTEMP-B75", side="yes", contracts=3, avg_price_cents=45)
        with patch("src.orchestrator.get_positions", return_value=[api_pos]):
            await orch._execute_exit(ctx, decision)

        # Should use best_bid (49) for YES side
        orch.executor.sell_position.assert_called_once_with(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=3,
            limit_price_cents=49,
        )

    @pytest.mark.asyncio
    async def test_execute_exit_no_position_is_noop(self):
        """Should do nothing if ctx.position is None."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        from src.orchestrator import MarketContext

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.position = None
        orch.market_contexts["KXTEMP-B75"] = ctx

        decision = ExitDecision(should_exit=True, reason="Test")

        orch.executor.sell_position = MagicMock()
        await orch._execute_exit(ctx, decision)

        orch.executor.sell_position.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_exit_dry_run_clears_position(self):
        """In dry_run mode, position should be cleared without API call."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)
        orch.dry_run = True

        from src.orchestrator import MarketContext

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.position = Position(
            ticker="KXTEMP-B75",
            side="no",
            contracts=5,
            avg_price_cents=60,
        )
        ctx.entry_edge = 0.05
        orch.market_contexts["KXTEMP-B75"] = ctx

        decision = ExitDecision(
            should_exit=True,
            reason="Test dry run exit",
            exit_price_cents=55,
        )

        await orch._execute_exit(ctx, decision)

        # Position should be cleared even in dry run
        assert ctx.position is None
        assert ctx.entry_edge is None

    @pytest.mark.asyncio
    async def test_execute_exit_keeps_position_on_sell_error(self):
        """Should NOT clear position if sell order returns error."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=False)

        from src.orchestrator import MarketContext

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.position = Position(
            ticker="KXTEMP-B75",
            side="yes",
            contracts=5,
            avg_price_cents=45,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        decision = ExitDecision(
            should_exit=True,
            reason="Test error",
            exit_price_cents=52,
        )

        orch.executor.sell_position = MagicMock(
            return_value=MagicMock(status="error", error="API timeout")
        )

        # Mock get_positions to return the position (Fix 6 verifies position on API)
        api_pos = Position(ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45)
        # Also mock _sync_positions_from_api since max retries triggers it
        with patch("src.orchestrator.get_positions", return_value=[api_pos]):
            await orch._execute_exit(ctx, decision)

        # Position should NOT be cleared because sell failed
        assert ctx.position is not None


# ============================================================
# Place Order Action Parameter
# ============================================================


class TestPlaceOrderAction:
    """Tests for the action parameter on place_order()."""

    def test_place_order_sell_action_dry_run(self):
        """place_order with action='sell' should work in dry run."""
        from src.ingestion.kalshi import place_order

        with patch("src.ingestion.kalshi.settings") as mock_settings:
            mock_settings.DRY_RUN = True
            result = place_order(
                ticker="HIGHNY-26APR16-T85",
                side="yes",
                price_cents=55,
                contracts=5,
                action="sell",
            )
        assert result.status == "dry_run"
        assert result.is_dry_run is True

    def test_place_order_invalid_action_raises(self):
        """place_order with invalid action should raise ValueError."""
        from src.ingestion.kalshi import place_order

        with pytest.raises(ValueError, match="action must be"):
            place_order(
                ticker="HIGHNY-T85",
                side="yes",
                price_cents=55,
                contracts=5,
                action="hold",
            )

    def test_place_order_buy_action_default(self):
        """place_order should default to action='buy'."""
        from src.ingestion.kalshi import place_order

        with patch("src.ingestion.kalshi.settings") as mock_settings:
            mock_settings.DRY_RUN = True
            result = place_order(
                ticker="HIGHNY-26APR16-T85",
                side="yes",
                price_cents=42,
                contracts=3,
            )
        assert result.status == "dry_run"


# ============================================================
# Position Sync (Fix 1)
# ============================================================


class TestPositionSync:
    """Tests for _sync_positions_from_api()."""

    @pytest.mark.asyncio
    async def test_sync_clears_stale_position(self):
        """Should clear in-memory positions that no longer exist on API."""
        from src.orchestrator import MarketContext

        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.position = Position(
            ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45,
        )
        ctx.entry_time = datetime.utcnow()
        ctx.entry_edge = 0.05
        ctx.state = MarketState.HOLDING
        orch.market_contexts["KXTEMP-B75"] = ctx

        # Mock get_positions to return empty (position settled/expired)
        with patch("src.orchestrator.get_positions", return_value=[]):
            await orch._sync_positions_from_api()

        assert ctx.position is None
        assert ctx.entry_time is None
        assert ctx.entry_edge is None
        assert ctx.state == MarketState.IDLE

    @pytest.mark.asyncio
    async def test_sync_keeps_valid_position(self):
        """Should keep in-memory positions that still exist on API."""
        from src.orchestrator import MarketContext

        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.position = Position(
            ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45,
        )
        ctx.state = MarketState.HOLDING
        orch.market_contexts["KXTEMP-B75"] = ctx

        # Mock get_positions to return the position (still held)
        api_pos = Position(ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45)
        with patch("src.orchestrator.get_positions", return_value=[api_pos]):
            await orch._sync_positions_from_api()

        assert ctx.position is not None
        assert ctx.state == MarketState.HOLDING

    @pytest.mark.asyncio
    async def test_sync_handles_api_failure(self):
        """Should not crash when API call fails."""
        from src.orchestrator import MarketContext

        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)
        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.position = Position(
            ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        with patch("src.orchestrator.get_positions", side_effect=Exception("API down")):
            await orch._sync_positions_from_api()

        # Position should not be affected by a failed sync
        assert ctx.position is not None


# ============================================================
# Exit Cooldown (Fix 2)
# ============================================================


class TestExitCooldown:
    """Tests for exit retry guard with cooldown."""

    @pytest.mark.asyncio
    async def test_cooldown_prevents_immediate_retry(self):
        """After a failed exit, cooldown should block next attempt."""
        import time as time_mod
        from src.orchestrator import MarketContext

        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=False)

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.position = Position(
            ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        decision = ExitDecision(should_exit=True, reason="Test", exit_price_cents=52)

        orch.executor.sell_position = MagicMock(
            return_value=MagicMock(status="error", error="API error")
        )

        # Mock get_positions so Fix 6 guard passes
        api_pos = Position(ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45)
        with patch("src.orchestrator.get_positions", return_value=[api_pos]):
            await orch._execute_exit(ctx, decision)

        # After failure, cooldown should be set
        assert "KXTEMP-B75" in orch._exit_cooldowns
        assert orch._exit_failure_counts.get("KXTEMP-B75", 0) == 1

        # Second attempt should be blocked by cooldown
        orch.executor.sell_position.reset_mock()
        with patch("src.orchestrator.get_positions", return_value=[api_pos]):
            await orch._execute_exit(ctx, decision)

        # sell_position should NOT have been called again (cooldown active)
        orch.executor.sell_position.assert_not_called()

    @pytest.mark.asyncio
    async def test_cooldown_cleared_on_success(self):
        """On successful exit, cooldown and failure count should be cleared."""
        from src.orchestrator import MarketContext

        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=False)

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.position = Position(
            ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        # Pre-set some failure state
        orch._exit_failure_counts["KXTEMP-B75"] = 1
        orch._exit_cooldowns["KXTEMP-B75"] = 0  # expired cooldown

        decision = ExitDecision(should_exit=True, reason="Test", exit_price_cents=52)
        orch.executor.sell_position = MagicMock(
            return_value=MagicMock(status="filled", error="")
        )

        api_pos = Position(ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45)
        with patch("src.orchestrator.get_positions", return_value=[api_pos]):
            await orch._execute_exit(ctx, decision)

        assert "KXTEMP-B75" not in orch._exit_failure_counts
        assert "KXTEMP-B75" not in orch._exit_cooldowns


# ============================================================
# Drawdown Reset (Fix 3)
# ============================================================


class TestDrawdownReset:
    """Tests for drawdown peak balance reset on startup."""

    @pytest.mark.asyncio
    async def test_drawdown_reset_triggers_when_above_50pct(self):
        """Peak should be reset to current balance when drawdown >= 50%."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        # Set up: peak was $100, current is $8 => 92% drawdown
        orch.risk_state.data.peak_balance_cents = 10000
        orch.risk_state.data.current_balance_cents = 800
        orch.bankroll = 8.00

        with patch("src.orchestrator.discover_markets_for_stations", return_value={"KNYC": []}), \
             patch("src.orchestrator.get_balance", return_value=8.00), \
             patch("src.orchestrator.get_positions", return_value=[]):
            await orch._discover_and_subscribe_markets()

        # Peak should be reset to current balance
        assert orch.risk_state.data.peak_balance_cents == 800

    @pytest.mark.asyncio
    async def test_drawdown_reset_does_not_trigger_below_50pct(self):
        """Peak should NOT be reset when drawdown < 50%."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)

        # Set up: peak was $100, current is $70 => 30% drawdown
        orch.risk_state.data.peak_balance_cents = 10000
        orch.risk_state.data.current_balance_cents = 7000
        orch.bankroll = 70.00

        with patch("src.orchestrator.discover_markets_for_stations", return_value={"KNYC": []}), \
             patch("src.orchestrator.get_balance", return_value=70.00), \
             patch("src.orchestrator.get_positions", return_value=[]):
            await orch._discover_and_subscribe_markets()

        # Peak should remain unchanged
        assert orch.risk_state.data.peak_balance_cents == 10000


# ============================================================
# Bracket Lock (Fix 4)
# ============================================================


class TestBracketLock:
    """Tests for bracket concentration lock."""

    def test_get_bracket_lock_returns_same_lock(self):
        """Same city:date should return the same lock."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)
        lock1 = orch._get_bracket_lock("NY", "26APR16")
        lock2 = orch._get_bracket_lock("NY", "26APR16")
        assert lock1 is lock2

    def test_get_bracket_lock_different_keys(self):
        """Different city:date keys should return different locks."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)
        lock1 = orch._get_bracket_lock("NY", "26APR16")
        lock2 = orch._get_bracket_lock("CHI", "26APR16")
        assert lock1 is not lock2

    def test_city_cooldown_initialized(self):
        """City cooldown tracking should be initialized."""
        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=True)
        assert isinstance(orch._city_last_trade_time, dict)
        assert orch._CITY_TRADE_COOLDOWN == 30.0


# ============================================================
# Sell Order reduce_only (Fix 5)
# ============================================================


class TestSellOrderReduceOnly:
    """Tests for reduce_only flag on sell orders."""

    def test_sell_order_has_reduce_only(self):
        """Sell orders should include reduce_only: True in the body."""
        from src.ingestion.kalshi import place_order

        with patch("src.ingestion.kalshi.settings") as mock_settings, \
             patch("src.ingestion.kalshi._request") as mock_request:
            mock_settings.DRY_RUN = False
            mock_settings.KALSHI_BASE_URL = "https://api.test.com"
            mock_request.return_value = {
                "order": {"order_id": "123", "status": "resting"}
            }
            place_order(
                ticker="HIGHNY-26APR16-T85",
                side="yes",
                price_cents=55,
                contracts=5,
                action="sell",
            )

        # Verify the body sent to _request includes reduce_only
        call_kwargs = mock_request.call_args
        body = call_kwargs.kwargs.get("json_body") or call_kwargs[1].get("json_body")
        assert body["reduce_only"] is True
        assert body["action"] == "sell"

    def test_buy_order_no_reduce_only(self):
        """Buy orders should NOT include reduce_only."""
        from src.ingestion.kalshi import place_order

        with patch("src.ingestion.kalshi.settings") as mock_settings, \
             patch("src.ingestion.kalshi._request") as mock_request:
            mock_settings.DRY_RUN = False
            mock_settings.KALSHI_BASE_URL = "https://api.test.com"
            mock_request.return_value = {
                "order": {"order_id": "123", "status": "resting"}
            }
            place_order(
                ticker="HIGHNY-26APR16-T85",
                side="yes",
                price_cents=42,
                contracts=3,
                action="buy",
            )

        call_kwargs = mock_request.call_args
        body = call_kwargs.kwargs.get("json_body") or call_kwargs[1].get("json_body")
        assert "reduce_only" not in body


# ============================================================
# No-Position Guard in _execute_exit (Fix 6)
# ============================================================


class TestNoPositionGuard:
    """Tests for the no-position guard that checks API before selling."""

    @pytest.mark.asyncio
    async def test_guard_clears_stale_position(self):
        """Should clear position and skip sell when API says no position."""
        from src.orchestrator import MarketContext

        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=False)

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.position = Position(
            ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        decision = ExitDecision(should_exit=True, reason="Test", exit_price_cents=52)
        orch.executor.sell_position = MagicMock()

        # Mock API returning empty positions (position already settled)
        with patch("src.orchestrator.get_positions", return_value=[]):
            await orch._execute_exit(ctx, decision)

        # Sell should NOT be called — guard caught stale position
        orch.executor.sell_position.assert_not_called()
        # Position should be cleared
        assert ctx.position is None
        assert ctx.state == MarketState.IDLE

    @pytest.mark.asyncio
    async def test_guard_allows_valid_position(self):
        """Should proceed with sell when API confirms position exists."""
        from src.orchestrator import MarketContext

        orch = KalshiBotOrchestrator(stations=["KNYC"], dry_run=False)

        ctx = MarketContext(ticker="KXTEMP-B75", station="KNYC")
        ctx.last_orderbook = _make_orderbook(mid=50)
        ctx.position = Position(
            ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45,
        )
        orch.market_contexts["KXTEMP-B75"] = ctx

        decision = ExitDecision(should_exit=True, reason="Test", exit_price_cents=52)
        orch.executor.sell_position = MagicMock(
            return_value=MagicMock(status="resting", error="")
        )

        api_pos = Position(ticker="KXTEMP-B75", side="yes", contracts=5, avg_price_cents=45)
        with patch("src.orchestrator.get_positions", return_value=[api_pos]):
            await orch._execute_exit(ctx, decision)

        # Sell should be called
        orch.executor.sell_position.assert_called_once()

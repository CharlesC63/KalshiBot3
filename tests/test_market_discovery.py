"""
Unit tests for market discovery functions.

Tests discover_active_markets(), discover_markets_for_stations(),
pagination handling, empty results, and series_ticker prefix logic.
"""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest

from src.ingestion.kalshi import (
    KalshiMarket,
    discover_active_markets,
    discover_markets_for_stations,
    _parse_market_response,
    _fetch_series_markets,
)


# --- Helpers ---


def _make_api_market(
    ticker: str = "HIGHNY-26APR16-T85",
    title: str = "Will NYC high exceed 85°F?",
    status: str = "active",
    yes_bid_dollars: str = "0.45",
    yes_ask_dollars: str = "0.55",
    last_price_dollars: str = "0.50",
    volume_fp: str = "1200",
    close_time: str = "2026-04-16T22:00:00Z",
) -> dict:
    """Create a mock market dict as returned by the Kalshi API."""
    return {
        "ticker": ticker,
        "title": title,
        "status": status,
        "yes_bid_dollars": yes_bid_dollars,
        "yes_ask_dollars": yes_ask_dollars,
        "last_price_dollars": last_price_dollars,
        "volume_fp": volume_fp,
        "close_time": close_time,
    }


# ============================================================
# _parse_market_response
# ============================================================


class TestParseMarketResponse:
    """Tests for _parse_market_response()."""

    def test_dollar_fields(self):
        raw = _make_api_market(
            yes_bid_dollars="0.30",
            yes_ask_dollars="0.70",
            last_price_dollars="0.52",
        )
        m = _parse_market_response(raw)
        assert isinstance(m, KalshiMarket)
        assert m.ticker == "HIGHNY-26APR16-T85"
        assert m.yes_bid == pytest.approx(0.30)
        assert m.yes_ask == pytest.approx(0.70)
        assert m.last_price == pytest.approx(0.52)

    def test_legacy_cent_fields(self):
        raw = {
            "ticker": "LOWNY-26APR16-T40",
            "title": "test",
            "status": "active",
            "yes_bid": 30,
            "yes_ask": 70,
            "last_price": 50,
            "volume": 500,
        }
        m = _parse_market_response(raw)
        assert m.yes_bid == pytest.approx(0.30)
        assert m.yes_ask == pytest.approx(0.70)
        assert m.last_price == pytest.approx(0.50)
        assert m.volume == 500

    def test_missing_price_fields_defaults(self):
        raw = {"ticker": "HIGHNY-26APR16-T85", "status": "active"}
        m = _parse_market_response(raw)
        assert m.yes_bid == 0.0
        assert m.yes_ask == 1.0
        assert m.last_price == 0.5

    def test_volume_fp_parsing(self):
        raw = _make_api_market(volume_fp="3500")
        m = _parse_market_response(raw)
        assert m.volume == 3500

    def test_close_time_parsing(self):
        raw = _make_api_market(close_time="2026-04-16T22:00:00Z")
        m = _parse_market_response(raw)
        assert m.close_time is not None
        assert m.close_time.hour == 22


# ============================================================
# _fetch_series_markets (pagination)
# ============================================================


class TestFetchSeriesMarkets:
    """Tests for _fetch_series_markets() pagination handling."""

    @patch("src.ingestion.kalshi._request")
    def test_single_page(self, mock_request):
        mock_request.return_value = {
            "markets": [_make_api_market(ticker="HIGHNY-T85")],
            "cursor": "",
        }
        markets = _fetch_series_markets("KXHIGHNY", "open")
        assert len(markets) == 1
        assert markets[0].ticker == "HIGHNY-T85"
        mock_request.assert_called_once()

    @patch("src.ingestion.kalshi._request")
    def test_pagination_two_pages(self, mock_request):
        mock_request.side_effect = [
            {
                "markets": [_make_api_market(ticker="HIGHNY-T85")],
                "cursor": "page2cursor",
            },
            {
                "markets": [_make_api_market(ticker="HIGHNY-T90")],
                "cursor": "",
            },
        ]
        markets = _fetch_series_markets("KXHIGHNY", "open")
        assert len(markets) == 2
        assert markets[0].ticker == "HIGHNY-T85"
        assert markets[1].ticker == "HIGHNY-T90"
        assert mock_request.call_count == 2

        # Second call should include cursor
        second_call = mock_request.call_args_list[1]
        params = second_call.kwargs.get("params") or second_call[1].get("params")
        assert params["cursor"] == "page2cursor"

    @patch("src.ingestion.kalshi._request")
    def test_empty_results(self, mock_request):
        mock_request.return_value = {"markets": [], "cursor": ""}
        markets = _fetch_series_markets("KXHIGHNY", "open")
        assert markets == []

    @patch("src.ingestion.kalshi._request")
    def test_api_error_returns_empty(self, mock_request):
        mock_request.side_effect = RuntimeError("API error")
        markets = _fetch_series_markets("KXHIGHNY", "open")
        assert markets == []


# ============================================================
# discover_active_markets
# ============================================================


class TestDiscoverActiveMarkets:
    """Tests for discover_active_markets()."""

    @patch("src.ingestion.kalshi._request")
    def test_returns_kalshi_market_objects(self, mock_request):
        mock_request.return_value = {
            "markets": [
                _make_api_market(ticker="HIGHNY-26APR16-T85"),
                _make_api_market(ticker="HIGHNY-26APR16-T90"),
            ],
            "cursor": "",
        }
        markets = discover_active_markets(series_prefixes=["HIGHNY"])
        assert len(markets) == 2
        assert all(isinstance(m, KalshiMarket) for m in markets)

    @patch("src.ingestion.kalshi._request")
    def test_kx_prefix_tried_first(self, mock_request):
        """When KX-prefixed query returns results, raw prefix is not tried."""
        mock_request.return_value = {
            "markets": [_make_api_market(ticker="HIGHNY-T85")],
            "cursor": "",
        }
        discover_active_markets(series_prefixes=["HIGHNY"])

        # Should have been called with KXHIGHNY
        first_call = mock_request.call_args_list[0]
        params = first_call.kwargs.get("params") or first_call[1].get("params")
        assert params["series_ticker"] == "KXHIGHNY"

    @patch("src.ingestion.kalshi._request")
    def test_fallback_to_raw_prefix(self, mock_request):
        """When KX-prefixed query returns 0 results, tries raw prefix."""
        mock_request.side_effect = [
            {"markets": [], "cursor": ""},  # KXHIGHNY -> empty
            {
                "markets": [_make_api_market(ticker="HIGHNY-T85")],
                "cursor": "",
            },  # HIGHNY -> found
        ]
        markets = discover_active_markets(series_prefixes=["HIGHNY"])
        assert len(markets) == 1
        assert mock_request.call_count == 2

        # Second call should use raw prefix
        second_call = mock_request.call_args_list[1]
        params = second_call.kwargs.get("params") or second_call[1].get("params")
        assert params["series_ticker"] == "HIGHNY"

    @patch("src.ingestion.kalshi._request")
    def test_no_duplicate_tickers(self, mock_request):
        """Same ticker from different prefix queries is not duplicated."""
        mock_request.return_value = {
            "markets": [_make_api_market(ticker="HIGHNY-T85")],
            "cursor": "",
        }
        # Query with two prefixes that might return same market
        markets = discover_active_markets(series_prefixes=["HIGHNY", "HIGHNY"])
        # First prefix returns the market; second prefix KXHIGHNY also returns it
        # but it should be deduplicated
        tickers = [m.ticker for m in markets]
        assert len(tickers) == len(set(tickers))

    @patch("src.ingestion.kalshi._request")
    def test_empty_results_all_prefixes(self, mock_request):
        mock_request.return_value = {"markets": [], "cursor": ""}
        markets = discover_active_markets(series_prefixes=["HIGHNY"])
        assert markets == []

    @patch("src.ingestion.kalshi._request")
    def test_uses_all_prefixes_when_none(self, mock_request):
        """When series_prefixes is None, uses all TICKER_PREFIX_TO_ICAO keys."""
        mock_request.return_value = {"markets": [], "cursor": ""}
        discover_active_markets(series_prefixes=None)
        # Should have called _request for each of the 30 prefixes
        # (each prefix tries KX first, gets empty, then raw, also empty = 2 calls each)
        assert mock_request.call_count == 60  # 30 prefixes * 2 attempts each


# ============================================================
# discover_markets_for_stations
# ============================================================


class TestDiscoverMarketsForStations:
    """Tests for discover_markets_for_stations()."""

    @patch("src.ingestion.kalshi._request")
    def test_groups_by_station(self, mock_request):
        def mock_api(method, path, params=None, json_body=None):
            series = params.get("series_ticker", "")
            if "HIGHNY" in series:
                return {
                    "markets": [_make_api_market(ticker="HIGHNY-T85")],
                    "cursor": "",
                }
            elif "LOWNY" in series:
                return {
                    "markets": [_make_api_market(ticker="LOWNY-T40")],
                    "cursor": "",
                }
            return {"markets": [], "cursor": ""}

        mock_request.side_effect = mock_api

        result = discover_markets_for_stations(["KNYC"])
        assert "KNYC" in result
        tickers = [m.ticker for m in result["KNYC"]]
        assert "HIGHNY-T85" in tickers
        assert "LOWNY-T40" in tickers

    @patch("src.ingestion.kalshi._request")
    def test_multiple_stations(self, mock_request):
        def mock_api(method, path, params=None, json_body=None):
            series = params.get("series_ticker", "")
            if "HIGHNY" in series:
                return {
                    "markets": [_make_api_market(ticker="HIGHNY-T85")],
                    "cursor": "",
                }
            elif "HIGHCHI" in series:
                return {
                    "markets": [_make_api_market(ticker="HIGHCHI-T80")],
                    "cursor": "",
                }
            return {"markets": [], "cursor": ""}

        mock_request.side_effect = mock_api

        result = discover_markets_for_stations(["KNYC", "KMDW"])
        assert "KNYC" in result
        assert "KMDW" in result
        assert any(m.ticker == "HIGHNY-T85" for m in result["KNYC"])
        assert any(m.ticker == "HIGHCHI-T80" for m in result["KMDW"])

    @patch("src.ingestion.kalshi._request")
    def test_unknown_station_returns_empty(self, mock_request):
        mock_request.return_value = {"markets": [], "cursor": ""}
        result = discover_markets_for_stations(["KXYZ"])
        assert result == {"KXYZ": []}

    @patch("src.ingestion.kalshi._request")
    def test_empty_stations_list(self, mock_request):
        result = discover_markets_for_stations([])
        assert result == {}
        mock_request.assert_not_called()

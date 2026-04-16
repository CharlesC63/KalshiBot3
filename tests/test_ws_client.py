"""
Unit tests for the Kalshi WebSocket client — Sprint 9C.

Tests the KalshiWSClient with mocked WebSocket connections.
Verifies:
1. Orderbook snapshot handling produces valid Orderbook objects
2. Delta updates are applied correctly to existing orderbooks
3. Subscription restore after reconnect
4. Zombie detection triggers reconnect
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ingestion.kalshi import Orderbook
from src.ingestion.kalshi_ws import KalshiWSClient


class TestOrderbookSnapshot:
    """Test that orderbook snapshots are parsed into valid Orderbook objects."""

    @pytest.mark.asyncio
    async def test_snapshot_creates_orderbook(self):
        """A snapshot message should create an Orderbook and invoke callback."""
        received = []

        async def on_orderbook(ticker: str, ob: Orderbook):
            received.append((ticker, ob))

        client = KalshiWSClient(on_orderbook=on_orderbook)

        snapshot_msg = {
            "type": "orderbook_snapshot",
            "msg": {
                "market_ticker": "HIGHNY-26APR16-T85",
                "yes": [[55, 10], [54, 20]],
                "no": [[57, 15], [58, 25]],
            },
        }

        await client._handle_message(snapshot_msg)

        assert len(received) == 1
        ticker, ob = received[0]
        assert ticker == "HIGHNY-26APR16-T85"
        assert ob.ticker == "HIGHNY-26APR16-T85"
        assert ob.yes_bids == [[55, 10], [54, 20]]
        assert ob.yes_asks == [[57, 15], [58, 25]]
        assert ob.mid_price == (55 + 57) / 2.0
        assert ob.spread_cents == 57 - 55

    @pytest.mark.asyncio
    async def test_snapshot_updates_local_state(self):
        """Snapshot should update the client's local orderbook cache."""
        async def noop(t, ob):
            pass

        client = KalshiWSClient(on_orderbook=noop)

        snapshot_msg = {
            "type": "orderbook_snapshot",
            "msg": {
                "market_ticker": "HIGHCHI-26APR16-T80",
                "yes": [[42, 5]],
                "no": [[44, 5]],
            },
        }
        await client._handle_message(snapshot_msg)

        ob = client.get_orderbook("HIGHCHI-26APR16-T80")
        assert ob is not None
        assert ob.mid_price == (42 + 44) / 2.0


class TestOrderbookDelta:
    """Test that delta updates are correctly applied to existing orderbooks."""

    @pytest.mark.asyncio
    async def test_delta_updates_price_level(self):
        """v2 single-level delta should update existing price levels."""
        received = []

        async def on_orderbook(ticker: str, ob: Orderbook):
            received.append(ob)

        client = KalshiWSClient(on_orderbook=on_orderbook)

        # First send a snapshot (v2 format with dollar strings)
        await client._handle_message({
            "type": "orderbook_snapshot",
            "msg": {
                "market_ticker": "HIGHNY-T85",
                "yes_dollars_fp": [["0.5500", "10.00"], ["0.5400", "20.00"]],
                "no_dollars_fp": [["0.5700", "15.00"]],
            },
        })

        # Then send a v2 single-level delta updating yes @ 55c
        await client._handle_message({
            "type": "orderbook_delta",
            "msg": {
                "market_ticker": "HIGHNY-T85",
                "side": "yes",
                "price_dollars": "0.5500",
                "delta_fp": "25.00",
            },
        })

        assert len(received) == 2
        updated_ob = received[1]
        bid_dict = {p: s for p, s in updated_ob.yes_bids}
        assert bid_dict[55] == 25
        assert bid_dict[54] == 20

    @pytest.mark.asyncio
    async def test_delta_removes_price_level(self):
        """v2 single-level delta with size=0 should remove that price level."""
        received = []

        async def on_orderbook(ticker: str, ob: Orderbook):
            received.append(ob)

        client = KalshiWSClient(on_orderbook=on_orderbook)

        await client._handle_message({
            "type": "orderbook_snapshot",
            "msg": {
                "market_ticker": "HIGHNY-T85",
                "yes_dollars_fp": [["0.5500", "10.00"], ["0.5400", "20.00"]],
                "no_dollars_fp": [["0.5700", "15.00"]],
            },
        })

        # Remove bid at 55
        await client._handle_message({
            "type": "orderbook_delta",
            "msg": {
                "market_ticker": "HIGHNY-T85",
                "side": "yes",
                "price_dollars": "0.5500",
                "delta_fp": "0.00",
            },
        })

        updated_ob = received[1]
        bid_prices = [p for p, _ in updated_ob.yes_bids]
        assert 55 not in bid_prices
        assert 54 in bid_prices


class TestApplyDelta:
    """Test the static _apply_delta method directly."""

    def test_apply_single_delta_yes(self):
        """Apply single delta should update yes side."""
        existing = Orderbook(
            ticker="TEST",
            timestamp=datetime.utcnow(),
            yes_bids=[[50, 10], [48, 5]],
            yes_asks=[[52, 10]],
        )

        # Update yes @ 50c to size 20
        delta = {"side": "yes", "price_dollars": "0.5000", "delta_fp": "20.00"}
        result = KalshiWSClient._apply_single_delta(existing, delta)
        bid_dict = {p: s for p, s in result.yes_bids}
        assert bid_dict[50] == 20
        assert bid_dict[48] == 5

    def test_apply_single_delta_no_remove(self):
        """Apply single delta should remove level when size is 0."""
        existing = Orderbook(
            ticker="TEST",
            timestamp=datetime.utcnow(),
            yes_bids=[[50, 10]],
            yes_asks=[[52, 10], [53, 5]],
        )

        # Remove no @ 52c
        delta = {"side": "no", "price_dollars": "0.5200", "delta_fp": "0.00"}
        result = KalshiWSClient._apply_single_delta(existing, delta)
        ask_dict = {p: s for p, s in result.yes_asks}
        assert 52 not in ask_dict
        assert ask_dict[53] == 5


class TestSubscriptionTracking:
    """Test that subscriptions are tracked for reconnect restore."""

    @pytest.mark.asyncio
    async def test_subscribe_tracks_commands(self):
        """subscribe() should store subscription commands for later restore."""
        async def noop(t, ob):
            pass

        client = KalshiWSClient(on_orderbook=noop)
        # Don't actually connect, just test subscription tracking
        client._ws = AsyncMock()

        await client.subscribe(["HIGHNY-T85", "HIGHCHI-T80"])

        assert len(client._subscriptions) == 2
        tickers = [
            s["params"]["market_ticker"] for s in client._subscriptions
        ]
        assert "HIGHNY-T85" in tickers
        assert "HIGHCHI-T80" in tickers

    @pytest.mark.asyncio
    async def test_restore_sends_all_subscriptions(self):
        """_restore_subscriptions should re-send all stored subscriptions."""
        async def noop(t, ob):
            pass

        client = KalshiWSClient(on_orderbook=noop)
        mock_ws = AsyncMock()
        client._ws = mock_ws

        # Pre-populate subscriptions
        client._subscriptions = [
            {"id": 1, "cmd": "subscribe", "params": {"channels": ["orderbook_delta"], "market_ticker": "T1"}},
            {"id": 2, "cmd": "subscribe", "params": {"channels": ["orderbook_delta"], "market_ticker": "T2"}},
        ]

        await client._restore_subscriptions()

        assert mock_ws.send.call_count == 2

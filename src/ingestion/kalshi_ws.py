"""
Kalshi WebSocket Client — Real-time orderbook streaming.

Ported from KalshiBot 2.0 WebSocket-first architecture with adaptations:
- RSA-PSS signing (instead of HMAC-SHA256)
- Uses existing Orderbook type from src/ingestion/kalshi.py
- Auto-reconnect with exponential backoff (1s to 60s)
- Zombie detection: force reconnect if no message in 120s
- Subscription restore after reconnect

Channels:
- orderbook_delta: Orderbook snapshots and incremental updates
- trade: Public trade feed
- fill: Private fill notifications (our orders)
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from typing import Any, Callable, Awaitable

from loguru import logger

from config.settings import settings
from src.ingestion.kalshi import Orderbook, _parse_ob_levels, Trade, _sign_request


class KalshiWSClient:
    """WebSocket client for real-time Kalshi market data.

    Connects to wss://api.elections.kalshi.com/trade-api/ws/v2 with RSA-PSS
    authentication. Subscribes to orderbook_delta, trade, and fill channels.
    Automatically reconnects with exponential backoff and restores subscriptions.

    Args:
        on_orderbook: Async callback for orderbook updates (ticker, Orderbook).
        on_trade: Optional async callback for trade events.
        on_fill: Optional async callback for fill events.
        reconnect_delay: Initial reconnect delay in seconds (default from settings).
        max_reconnect_delay: Max reconnect delay in seconds (default from settings).
        zombie_timeout: Force reconnect if no message in this many seconds.
    """

    def __init__(
        self,
        on_orderbook: Callable[[str, Orderbook], Awaitable[None]],
        on_trade: Callable[[dict], Awaitable[None]] | None = None,
        on_fill: Callable[[dict], Awaitable[None]] | None = None,
        reconnect_delay: float | None = None,
        max_reconnect_delay: float | None = None,
        zombie_timeout: float | None = None,
    ):
        self.on_orderbook = on_orderbook
        self.on_trade = on_trade
        self.on_fill = on_fill

        self._reconnect_delay = reconnect_delay or settings.WS_RECONNECT_DELAY
        self._max_reconnect_delay = max_reconnect_delay or settings.WS_MAX_RECONNECT_DELAY
        self._zombie_timeout = zombie_timeout or settings.WS_ZOMBIE_TIMEOUT

        self._ws = None
        self._running = False
        self._subscriptions: list[dict] = []
        self._current_delay = self._reconnect_delay
        self._last_message_time: float = 0.0
        self._msg_id_counter = 1

        # Local orderbook state for applying deltas
        self._orderbooks: dict[str, Orderbook] = {}

    @property
    def connected(self) -> bool:
        """Whether the WebSocket is currently connected."""
        return self._ws is not None and self._running

    def _build_auth_headers(self) -> dict[str, str]:
        """Build authentication headers for WebSocket handshake.

        Kalshi requires auth via HTTP headers (not query params):
        - KALSHI-ACCESS-KEY: API key ID
        - KALSHI-ACCESS-SIGNATURE: RSA-PSS signature of timestamp+GET+path
        - KALSHI-ACCESS-TIMESTAMP: Unix timestamp in milliseconds
        """
        timestamp_ms = int(time.time() * 1000)
        path = "/trade-api/ws/v2"
        signature = _sign_request(timestamp_ms, "GET", path)

        return {
            "KALSHI-ACCESS-KEY": settings.KALSHI_API_KEY,
            "KALSHI-ACCESS-SIGNATURE": signature,
            "KALSHI-ACCESS-TIMESTAMP": str(timestamp_ms),
        }

    async def connect(self) -> None:
        """Establish WebSocket connection with RSA-PSS authentication via headers."""
        import websockets

        auth_headers = self._build_auth_headers()

        try:
            self._ws = await websockets.connect(
                settings.KALSHI_WS_URL,
                extra_headers=auth_headers,
                ping_interval=30,
                ping_timeout=10,
                close_timeout=5,
            )
            self._running = True
            self._last_message_time = time.monotonic()
            self._current_delay = self._reconnect_delay
            logger.info("Connected to Kalshi WebSocket")
        except Exception as e:
            logger.error(f"WebSocket connection failed: {e}")
            raise

    async def subscribe(
        self,
        tickers: list[str],
        channels: list[str] | None = None,
    ) -> None:
        """Subscribe to channels for the given tickers.

        Args:
            tickers: List of market tickers to subscribe to.
            channels: Channels to subscribe to. Default: orderbook_delta, trade, fill.
        """
        if channels is None:
            channels = ["orderbook_delta", "trade", "fill"]

        for ticker in tickers:
            sub_cmd = {
                "id": self._next_msg_id(),
                "cmd": "subscribe",
                "params": {
                    "channels": channels,
                    "market_ticker": ticker,
                },
            }
            # Store for reconnect restore
            self._subscriptions.append(sub_cmd)

            if self._ws:
                await self._ws.send(json.dumps(sub_cmd))
                logger.debug(f"Subscribed to {channels} for {ticker}")

    async def _restore_subscriptions(self) -> None:
        """Restore all subscriptions after a reconnect."""
        if not self._ws or not self._subscriptions:
            return

        for sub_cmd in self._subscriptions:
            # Refresh the message ID
            sub_cmd["id"] = self._next_msg_id()
            try:
                await self._ws.send(json.dumps(sub_cmd))
            except Exception as e:
                logger.error(f"Failed to restore subscription: {e}")

        logger.info(f"Restored {len(self._subscriptions)} subscriptions after reconnect")

    async def listen(self) -> None:
        """Main listen loop. Processes messages and handles reconnects.

        This method runs forever until stop() is called. It handles:
        - Message parsing and dispatch to callbacks
        - Zombie detection (no message in 120s)
        - Auto-reconnect with exponential backoff
        """
        while self._running:
            try:
                if not self._ws:
                    await self.connect()
                    await self._restore_subscriptions()

                # Start zombie detector alongside message processing
                zombie_task = asyncio.create_task(self._zombie_detector())
                try:
                    await self._process_messages()
                finally:
                    zombie_task.cancel()
                    try:
                        await zombie_task
                    except asyncio.CancelledError:
                        pass

            except asyncio.CancelledError:
                break
            except Exception as e:
                if not self._running:
                    break
                logger.error(f"WebSocket error: {e}")
                await self._reconnect()

    async def _process_messages(self) -> None:
        """Process incoming WebSocket messages."""
        if not self._ws:
            return

        try:
            async for raw_msg in self._ws:
                if not self._running:
                    break

                self._last_message_time = time.monotonic()

                try:
                    msg = json.loads(raw_msg)
                    await self._handle_message(msg)
                except json.JSONDecodeError:
                    logger.warning(f"Invalid JSON from WebSocket: {str(raw_msg)[:200]}")
                except Exception as e:
                    logger.error(f"Error handling WebSocket message: {e}")

        except Exception as e:
            if self._running:
                raise

    async def _handle_message(self, msg: dict) -> None:
        """Route a parsed WebSocket message to the appropriate handler."""
        msg_type = msg.get("type", "")
        data = msg.get("msg", {})

        if msg_type in ("orderbook_snapshot", "orderbook_delta"):
            await self._handle_orderbook(msg_type, data)
        elif msg_type == "trade":
            if self.on_trade:
                await self.on_trade(data)
        elif msg_type == "fill":
            if self.on_fill:
                await self.on_fill(data)
        elif msg_type == "error":
            logger.error(f"WebSocket error message: {data}")
        elif msg_type == "subscribed":
            logger.debug(f"Subscription confirmed: {data}")

    async def _handle_orderbook(self, msg_type: str, data: dict) -> None:
        """Handle orderbook snapshot or delta update.

        On snapshot: replace the local orderbook entirely.
        On delta: apply incremental updates to the local orderbook.
        Then invoke the on_orderbook callback.
        """
        ticker = data.get("market_ticker", "")
        if not ticker:
            return

        # v2 API may use yes_dollars/no_dollars or yes/no keys
        yes_raw = data.get("yes_dollars", data.get("yes", []))
        no_raw = data.get("no_dollars", data.get("no", []))

        if msg_type == "orderbook_snapshot":
            orderbook = Orderbook(
                ticker=ticker,
                timestamp=datetime.utcnow(),
                yes_bids=_parse_ob_levels(yes_raw),
                yes_asks=_parse_ob_levels(no_raw),
            )
            self._orderbooks[ticker] = orderbook
        else:
            # Delta update — apply to existing orderbook
            existing = self._orderbooks.get(ticker)
            if existing is None:
                # No snapshot yet; treat delta as snapshot
                orderbook = Orderbook(
                    ticker=ticker,
                    timestamp=datetime.utcnow(),
                    yes_bids=_parse_ob_levels(yes_raw),
                    yes_asks=_parse_ob_levels(no_raw),
                )
                self._orderbooks[ticker] = orderbook
            else:
                orderbook = self._apply_delta(existing, yes_raw, no_raw)
                self._orderbooks[ticker] = orderbook

        await self.on_orderbook(ticker, self._orderbooks[ticker])

    @staticmethod
    def _apply_delta(existing: Orderbook, yes_raw: list, no_raw: list) -> Orderbook:
        """Apply an orderbook delta to produce an updated orderbook.

        Delta format: each price level is [price, new_size] (dollar strings or cent ints).
        If new_size is 0, remove that price level.
        """
        yes_bids = {price: size for price, size in existing.yes_bids}
        yes_asks = {price: size for price, size in existing.yes_asks}

        for level in _parse_ob_levels(yes_raw):
            price, size = level
            if size == 0:
                yes_bids.pop(price, None)
            else:
                yes_bids[price] = size

        for level in _parse_ob_levels(no_raw):
            price, size = level
            if size == 0:
                yes_asks.pop(price, None)
            else:
                yes_asks[price] = size

        # Reconstruct sorted lists
        sorted_bids = sorted(yes_bids.items(), key=lambda x: -x[0])
        sorted_asks = sorted(yes_asks.items(), key=lambda x: x[0])

        return Orderbook(
            ticker=existing.ticker,
            timestamp=datetime.utcnow(),
            yes_bids=[list(p) for p in sorted_bids],
            yes_asks=[list(p) for p in sorted_asks],
        )

    async def _zombie_detector(self) -> None:
        """Force reconnect if no message received within zombie_timeout seconds."""
        while self._running:
            await asyncio.sleep(10)  # Check every 10 seconds
            elapsed = time.monotonic() - self._last_message_time
            if elapsed > self._zombie_timeout:
                logger.warning(
                    f"WebSocket zombie detected: no message in {elapsed:.0f}s "
                    f"(timeout={self._zombie_timeout}s). Forcing reconnect."
                )
                if self._ws:
                    await self._ws.close()
                    self._ws = None
                break

    async def _reconnect(self) -> None:
        """Reconnect with exponential backoff."""
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

        logger.info(f"Reconnecting in {self._current_delay:.1f}s...")
        await asyncio.sleep(self._current_delay)

        # Exponential backoff with cap
        self._current_delay = min(
            self._current_delay * 2,
            self._max_reconnect_delay,
        )

        try:
            await self.connect()
            await self._restore_subscriptions()
        except Exception as e:
            logger.error(f"Reconnect failed: {e}")

    async def stop(self) -> None:
        """Gracefully stop the WebSocket client."""
        self._running = False
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        logger.info("WebSocket client stopped")

    def get_orderbook(self, ticker: str) -> Orderbook | None:
        """Get the latest local orderbook for a ticker."""
        return self._orderbooks.get(ticker)

    def _next_msg_id(self) -> int:
        """Generate a unique message ID for WebSocket commands."""
        self._msg_id_counter += 1
        return self._msg_id_counter

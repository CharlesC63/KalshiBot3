"""
Kalshi REST + WebSocket Client — Market Data and Order Execution.

Implements the complete Kalshi trading API v2 with:
- RSA-PSS request signing for authentication
- Rate limiting (10 req/sec with token bucket)
- Exponential backoff on failures
- DRY_RUN mode interception for paper trading
- WebSocket orderbook streaming

API Base: https://api.elections.kalshi.com/trade-api/v2
WebSocket: wss://api.elections.kalshi.com/trade-api/ws/v2

AUTHENTICATION:
    Kalshi uses RSA-PSS signing. Each request includes:
    - Timestamp in milliseconds
    - Signature = RSA-PSS(private_key, timestamp + method + path)
    The API key ID is sent in the header.

RATE LIMITING:
    Kalshi allows 10 requests per second. We implement a token bucket
    rate limiter to stay safely under this limit. Exceeding the limit
    results in 429 responses and potential temporary bans.

DRY RUN:
    When DRY_RUN=True (default), all order-placing functions log the
    intended order but do NOT send it to Kalshi. This is critical for
    testing — you must verify the bot's behavior in paper mode before
    risking real money.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

import httpx
import pandas as pd
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
from loguru import logger

from config.settings import settings


# --- Data Classes ---


@dataclass
class KalshiMarket:
    """A Kalshi market with its current state."""

    ticker: str
    title: str
    status: str  # "open", "closed", "settled"
    close_time: datetime | None = None
    result: str | None = None  # "yes", "no", or None if unsettled
    yes_bid: float = 0.0
    yes_ask: float = 1.0
    last_price: float = 0.5
    volume: int = 0


@dataclass
class Orderbook:
    """Kalshi orderbook snapshot.

    Following KalshiBot 2.0 convention:
        yes_bids: YES-side bids [[price_cents, size], ...] sorted descending.
        yes_asks: YES-side asks [[price_cents, size], ...] sorted ascending.
            These are derived from NO bids: YES ask = 100 - NO bid.
        no_bids_raw: Raw NO-side bids for delta application.
        mid_price: Midpoint between best YES bid and best YES ask in cents.
        spread_cents: Spread between best YES bid and ask.
    """

    ticker: str
    timestamp: datetime
    yes_bids: list[list[int]]  # [[price_cents, size], ...] descending
    yes_asks: list[list[int]]  # [[price_cents, size], ...] ascending (converted from NO)
    no_bids_raw: list[list[int]] = field(default_factory=list)  # raw NO bids for deltas
    mid_price: float = 0.0
    spread_cents: float = 0.0
    depth_imbalance: float = 0.0
    best_bid: int | None = None
    best_ask: int | None = None

    def __post_init__(self):
        if self.yes_bids and self.yes_asks:
            self.best_bid = self.yes_bids[0][0]   # highest YES bid
            self.best_ask = self.yes_asks[0][0]    # lowest YES ask (already converted)
            self.mid_price = (self.best_bid + self.best_ask) / 2.0
            self.spread_cents = self.best_ask - self.best_bid

            total_bid = sum(s for _, s in self.yes_bids)
            total_ask = sum(s for _, s in self.yes_asks)
            total = total_bid + total_ask
            self.depth_imbalance = (total_bid - total_ask) / total if total > 0 else 0.0


@dataclass
class Trade:
    """A single trade execution."""

    ticker: str
    price_cents: int
    count: int
    side: str  # "yes" or "no"
    created_time: datetime | None = None


@dataclass
class OrderResponse:
    """Response from placing an order."""

    order_id: str
    ticker: str
    side: str
    price_cents: int
    contracts: int
    status: str  # "resting", "filled", "cancelled"
    is_dry_run: bool = False


@dataclass
class Position:
    """An open position on Kalshi."""

    ticker: str
    side: str  # "yes" or "no"
    contracts: int
    avg_price_cents: float
    market_price_cents: float = 0.0
    unrealized_pnl_cents: float = 0.0


# --- Rate Limiter ---


class TokenBucketRateLimiter:
    """Token bucket rate limiter for Kalshi API (10 req/sec).

    Uses a simple token bucket algorithm:
    - Bucket holds up to 10 tokens
    - 10 tokens added per second
    - Each request consumes 1 token
    - If no tokens available, sleep until one is available
    """

    def __init__(self, rate: float = 10.0, burst: int = 10):
        self._rate = rate
        self._burst = burst
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock() if asyncio.get_event_loop().is_running() else None

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
        self._last_refill = now

    def acquire_sync(self) -> None:
        """Synchronous token acquisition with sleep if needed."""
        self._refill()
        while self._tokens < 1.0:
            sleep_time = (1.0 - self._tokens) / self._rate
            time.sleep(sleep_time)
            self._refill()
        self._tokens -= 1.0

    async def acquire_async(self) -> None:
        """Async token acquisition with sleep if needed."""
        self._refill()
        while self._tokens < 1.0:
            sleep_time = (1.0 - self._tokens) / self._rate
            await asyncio.sleep(sleep_time)
            self._refill()
        self._tokens -= 1.0


# --- RSA-PSS Signing ---


def _load_rsa_key():
    """Load the RSA private key from settings (cached after first load)."""
    if not hasattr(_load_rsa_key, "_cached_key"):
        pem = settings.KALSHI_API_SECRET_RSA
        if not pem:
            # Fallback: try legacy secret field
            pem = settings.KALSHI_API_SECRET
        if not pem:
            raise ValueError("No Kalshi API RSA key configured. Set KALSHI_API_SECRET_RSA in .env")
        _load_rsa_key._cached_key = serialization.load_pem_private_key(
            pem.encode(), password=None
        )
    return _load_rsa_key._cached_key


def _sign_request(
    timestamp_ms: int,
    method: str,
    path: str,
) -> str:
    """Generate RSA-PSS signature for Kalshi API authentication.

    Kalshi signs: timestamp_ms + method (uppercase) + path (without query params)
    Uses RSA-PSS with SHA-256 and digest-length salt (per Kalshi docs).
    """
    path_without_query = path.split("?")[0]
    message = f"{timestamp_ms}{method.upper()}{path_without_query}"
    private_key = _load_rsa_key()
    signature = private_key.sign(
        message.encode(),
        asym_padding.PSS(
            mgf=asym_padding.MGF1(hashes.SHA256()),
            salt_length=asym_padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return base64.b64encode(signature).decode()


def _auth_headers(method: str, path: str) -> dict[str, str]:
    """Generate authentication headers for a Kalshi API request."""
    timestamp_ms = int(time.time() * 1000)
    signature = _sign_request(timestamp_ms, method, path)
    return {
        "KALSHI-ACCESS-KEY": settings.KALSHI_API_KEY,
        "KALSHI-ACCESS-SIGNATURE": signature,
        "KALSHI-ACCESS-TIMESTAMP": str(timestamp_ms),
        "Content-Type": "application/json",
    }


# --- API Client (module-level functions) ---

_rate_limiter = TokenBucketRateLimiter(rate=10.0, burst=10)
_max_retries = 3
_base_backoff = 0.5  # seconds


def _request(
    method: str,
    path: str,
    params: dict | None = None,
    json_body: dict | None = None,
) -> dict:
    """Make an authenticated request to the Kalshi API with rate limiting and retry.

    Implements exponential backoff: wait 0.5s, 1s, 2s on retries.
    """
    _rate_limiter.acquire_sync()

    url = f"{settings.KALSHI_BASE_URL}{path}"
    # Kalshi requires signing the full API path including /trade-api/v2 prefix
    full_path = f"/trade-api/v2{path}"
    headers = _auth_headers(method, full_path)

    for attempt in range(_max_retries):
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.request(
                    method=method,
                    url=url,
                    headers=headers,
                    params=params,
                    json=json_body,
                )

                if resp.status_code == 429:
                    # Rate limited — back off
                    wait = _base_backoff * (2**attempt)
                    logger.warning(f"Rate limited by Kalshi, waiting {wait:.1f}s")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                return resp.json()

        except httpx.HTTPStatusError as e:
            # Log the response body for all errors so we can diagnose
            try:
                err_body = e.response.text
            except Exception:
                err_body = "<could not read body>"
            logger.error(
                f"Kalshi API {e.response.status_code} {method} {path}: {err_body}"
            )
            if attempt < _max_retries - 1 and e.response.status_code >= 500:
                wait = _base_backoff * (2**attempt)
                logger.warning(f"Kalshi API error {e.response.status_code}, retry in {wait:.1f}s")
                time.sleep(wait)
                continue
            raise

        except httpx.HTTPError as e:
            if attempt < _max_retries - 1:
                wait = _base_backoff * (2**attempt)
                logger.warning(f"Kalshi request error: {e}, retry in {wait:.1f}s")
                time.sleep(wait)
                continue
            raise

    raise RuntimeError(f"Kalshi API request failed after {_max_retries} retries")


# --- Market Data Functions ---


def get_market(ticker: str) -> KalshiMarket:
    """Fetch a single market by ticker.

    Args:
        ticker: Kalshi market ticker (e.g., "HIGHNY-26APR16-T85").

    Returns:
        KalshiMarket with current state.
    """
    data = _request("GET", f"/markets/{ticker}")
    market = data.get("market", data)

    close_time = None
    if market.get("close_time"):
        close_time = datetime.fromisoformat(
            market["close_time"].replace("Z", "+00:00")
        )

    return KalshiMarket(
        ticker=market["ticker"],
        title=market.get("title", ""),
        status=market.get("status", "unknown"),
        close_time=close_time,
        result=market.get("result"),
        yes_bid=market.get("yes_bid", 0) / 100.0,
        yes_ask=market.get("yes_ask", 100) / 100.0,
        last_price=market.get("last_price", 50) / 100.0,
        volume=market.get("volume", 0),
    )


def _no_bids_to_yes_asks(no_bids: list[list[int]]) -> list[list[int]]:
    """Convert raw NO bids to YES asks (KalshiBot 2.0 convention).

    NO bid at price P = YES ask at price (100 - P).
    Returns sorted ascending by YES ask price (lowest first).
    """
    yes_asks = [[100 - price, size] for price, size in no_bids]
    yes_asks.sort(key=lambda x: x[0])  # ascending
    return yes_asks


def _parse_ob_levels(raw_levels: list) -> list[list[int]]:
    """Convert orderbook levels to [[price_cents, size], ...] format.

    Kalshi API v2 returns levels as ["0.1200", "2.00"] (dollar strings).
    Legacy format was [[price_cents, size]] (int pairs).
    """
    result = []
    for level in raw_levels:
        if isinstance(level, (list, tuple)) and len(level) == 2:
            price_raw, size_raw = level
            if isinstance(price_raw, str):
                # Dollar string format: "0.1200" -> 12 cents
                price_cents = int(round(float(price_raw) * 100))
                size = int(round(float(size_raw)))
            else:
                # Legacy int format: already in cents
                price_cents = int(price_raw)
                size = int(size_raw)
            result.append([price_cents, size])
    return result


def get_orderbook(ticker: str, depth: int = 10) -> Orderbook:
    """Fetch the current orderbook for a market.

    Args:
        ticker: Market ticker.
        depth: Number of price levels to fetch (default: 10).

    Returns:
        Orderbook with bids, asks, mid price, and spread.
    """
    data = _request("GET", f"/markets/{ticker}/orderbook", params={"depth": depth})

    # v2 API returns {"orderbook_fp": {"yes_dollars": [...], "no_dollars": [...]}}
    # Legacy returned {"orderbook": {"yes": [...], "no": [...]}}
    ob_fp = data.get("orderbook_fp", {})
    ob_legacy = data.get("orderbook", {})

    if ob_fp:
        yes_raw = ob_fp.get("yes_dollars", [])
        no_raw = ob_fp.get("no_dollars", [])
    else:
        yes_raw = ob_legacy.get("yes", [])
        no_raw = ob_legacy.get("no", [])

    yes_bids = sorted(_parse_ob_levels(yes_raw), key=lambda x: -x[0])  # descending
    no_bids_raw = sorted(_parse_ob_levels(no_raw), key=lambda x: -x[0])  # descending by NO price
    yes_asks = _no_bids_to_yes_asks(no_bids_raw)  # convert: YES ask = 100 - NO bid

    return Orderbook(
        ticker=ticker,
        timestamp=datetime.utcnow(),
        yes_bids=yes_bids,
        yes_asks=yes_asks,
        no_bids_raw=no_bids_raw,
    )


def get_trades(ticker: str, limit: int = 100) -> list[Trade]:
    """Fetch recent trades for a market.

    Args:
        ticker: Market ticker.
        limit: Maximum number of trades to return (default: 100).

    Returns:
        List of Trade objects, newest first.
    """
    data = _request("GET", f"/markets/{ticker}/trades", params={"limit": limit})

    trades = []
    for t in data.get("trades", []):
        created = None
        if t.get("created_time"):
            created = datetime.fromisoformat(
                t["created_time"].replace("Z", "+00:00")
            )
        trades.append(
            Trade(
                ticker=ticker,
                price_cents=int(round(float(t.get("yes_price_dollars", "0")) * 100)),
                count=int(round(float(t.get("count_fp", "0")))),
                side="yes" if t.get("taker_side") == "yes" else "no",
                created_time=created,
            )
        )

    return trades


def get_market_history(ticker: str, limit: int = 500) -> pd.DataFrame:
    """Fetch historical trade data for a market.

    Returns:
        DataFrame with columns [timestamp, price_cents, volume, side].
    """
    trades = get_trades(ticker, limit=limit)

    if not trades:
        return pd.DataFrame(columns=["timestamp", "price_cents", "volume", "side"])

    rows = [
        {
            "timestamp": t.created_time,
            "price_cents": t.price_cents,
            "volume": t.count,
            "side": t.side,
        }
        for t in trades
    ]

    return pd.DataFrame(rows)


# --- Order Functions ---


def place_order(
    ticker: str,
    side: str,
    price_cents: int,
    contracts: int,
    order_type: str = "limit",
    action: str = "buy",
) -> OrderResponse:
    """Place an order on Kalshi.

    DRY_RUN INTERCEPTION: When settings.DRY_RUN is True (default),
    this function logs the intended order but does NOT send it to Kalshi.
    This is the safety net that prevents accidental live trading.

    Args:
        ticker: Market ticker.
        side: "yes" or "no".
        price_cents: Price in cents (1-99).
        contracts: Number of contracts.
        order_type: "limit" (default) or "market".
        action: "buy" (default) or "sell".

    Returns:
        OrderResponse with order details and status.
    """
    if action not in ("buy", "sell"):
        raise ValueError(f"action must be 'buy' or 'sell', got '{action}'")

    if settings.DRY_RUN:
        logger.info(
            f"[DRY RUN] Would place order: {action.upper()} {side.upper()} {contracts}x "
            f"{ticker} @ {price_cents}¢ ({order_type})"
        )
        return OrderResponse(
            order_id=f"dry_run_{int(time.time())}",
            ticker=ticker,
            side=side,
            price_cents=price_cents,
            contracts=contracts,
            status="dry_run",
            is_dry_run=True,
        )

    body = {
        "ticker": ticker,
        "action": action,
        "side": side,
        "type": order_type,
        "count": contracts,
        "client_order_id": str(uuid.uuid4()),
    }
    if order_type == "limit":
        price_dollars = f"{price_cents / 100:.2f}"
        body["yes_price_dollars" if side == "yes" else "no_price_dollars"] = price_dollars

    # For sell orders, set reduce_only to avoid needing extra collateral
    if action == "sell":
        body["reduce_only"] = True

    logger.info(f"Submitting order: {body}")

    data = _request("POST", "/portfolio/orders", json_body=body)
    order = data.get("order", data)

    logger.info(
        f"Order placed: {action.upper()} {side.upper()} {contracts}x {ticker} @ {price_cents}¢ "
        f"-> {order.get('status', 'unknown')}"
    )

    return OrderResponse(
        order_id=order.get("order_id", ""),
        ticker=ticker,
        side=side,
        price_cents=price_cents,
        contracts=contracts,
        status=order.get("status", "unknown"),
        is_dry_run=False,
    )


def cancel_order(order_id: str) -> bool:
    """Cancel a resting order.

    Args:
        order_id: The order ID to cancel.

    Returns:
        True if successfully cancelled.
    """
    if settings.DRY_RUN:
        logger.info(f"[DRY RUN] Would cancel order: {order_id}")
        return True

    try:
        _request("DELETE", f"/portfolio/orders/{order_id}")
        logger.info(f"Order cancelled: {order_id}")
        return True
    except httpx.HTTPStatusError as e:
        logger.warning(f"Failed to cancel order {order_id}: {e}")
        return False


def get_positions() -> list[Position]:
    """Fetch all current open positions.

    Returns:
        List of Position objects.
    """
    data = _request("GET", "/portfolio/positions")

    positions = []
    for p in data.get("market_positions", []):
        position_fp_val = float(p.get("position_fp", "0"))
        contracts = abs(round(position_fp_val))
        if contracts == 0:
            continue

        side = "yes" if position_fp_val > 0 else "no"
        total_traded = float(p.get("total_traded_dollars", "0"))
        avg_price_cents = (
            round(total_traded / contracts * 100, 2) if contracts > 0 else 0.0
        )
        positions.append(
            Position(
                ticker=p.get("ticker", ""),
                side=side,
                contracts=contracts,
                avg_price_cents=avg_price_cents,
                market_price_cents=0.0,
            )
        )

    return positions


def get_balance() -> float:
    """Fetch current account balance in dollars.

    Returns:
        Account balance as a float (e.g., 1000.00).
    """
    data = _request("GET", "/portfolio/balance")
    balance_cents = data.get("balance", 0)
    return balance_cents / 100.0


# --- Market Discovery ---


def _parse_market_response(market: dict) -> KalshiMarket:
    """Parse a market dict from the Kalshi API into a KalshiMarket object.

    Handles both dollar-denominated fields (yes_bid_dollars, yes_ask_dollars)
    and legacy cent-based fields (yes_bid, yes_ask) as fallback.
    """
    close_time = None
    if market.get("close_time"):
        close_time = datetime.fromisoformat(
            market["close_time"].replace("Z", "+00:00")
        )

    # Dollar-denominated fields (strings like "0.45") — preferred
    if market.get("yes_bid_dollars") is not None:
        yes_bid = float(market["yes_bid_dollars"])
    elif market.get("yes_bid") is not None:
        yes_bid = market["yes_bid"] / 100.0
    else:
        yes_bid = 0.0

    if market.get("yes_ask_dollars") is not None:
        yes_ask = float(market["yes_ask_dollars"])
    elif market.get("yes_ask") is not None:
        yes_ask = market["yes_ask"] / 100.0
    else:
        yes_ask = 1.0

    if market.get("last_price_dollars") is not None:
        last_price = float(market["last_price_dollars"])
    elif market.get("last_price") is not None:
        last_price = market["last_price"] / 100.0
    else:
        last_price = 0.5

    volume = market.get("volume", 0)
    if market.get("volume_fp") is not None:
        try:
            volume = int(float(market["volume_fp"]))
        except (ValueError, TypeError):
            pass

    return KalshiMarket(
        ticker=market["ticker"],
        title=market.get("title", ""),
        status=market.get("status", "unknown"),
        close_time=close_time,
        result=market.get("result"),
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        last_price=last_price,
        volume=volume,
    )


def discover_active_markets(
    series_prefixes: list[str] | None = None,
    status: str = "open",
) -> list[KalshiMarket]:
    """Discover active weather markets on Kalshi.

    Queries GET /markets for each series ticker prefix, filtering by status.
    Paginates through all results automatically.

    For each prefix, tries the KX-prefixed series_ticker first (e.g. KXHIGHNY).
    If that returns 0 results, falls back to the raw prefix (e.g. HIGHNY).

    Args:
        series_prefixes: Ticker prefixes to search (e.g., ["HIGHNY", "LOWNY"]).
            If None, uses all prefixes from TICKER_PREFIX_TO_ICAO.
        status: Market status filter. Default "open" for tradeable markets.

    Returns:
        List of KalshiMarket objects for all discovered markets.
    """
    from src.settlement.intelligence import TICKER_PREFIX_TO_ICAO

    if series_prefixes is None:
        series_prefixes = list(TICKER_PREFIX_TO_ICAO.keys())

    all_markets: list[KalshiMarket] = []
    seen_tickers: set[str] = set()

    for prefix in series_prefixes:
        # Try KX-prefixed first, then raw prefix
        candidates = [f"KX{prefix}", prefix]
        found_for_prefix = False

        for series_ticker in candidates:
            markets = _fetch_series_markets(series_ticker, status)
            if markets:
                for m in markets:
                    if m.ticker not in seen_tickers:
                        seen_tickers.add(m.ticker)
                        all_markets.append(m)
                logger.info(
                    f"Discovered {len(markets)} markets for series {series_ticker}"
                )
                found_for_prefix = True
                break  # Got results, skip fallback

        if not found_for_prefix:
            logger.debug(f"No markets found for prefix {prefix}")

    logger.info(f"Total markets discovered: {len(all_markets)}")
    return all_markets


def _fetch_series_markets(series_ticker: str, status: str) -> list[KalshiMarket]:
    """Fetch all markets for a single series_ticker, handling pagination."""
    markets: list[KalshiMarket] = []
    cursor: str | None = None

    while True:
        params: dict[str, Any] = {
            "series_ticker": series_ticker,
            "status": status,
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor

        try:
            data = _request("GET", "/markets", params=params)
        except Exception as e:
            logger.warning(f"Failed to fetch markets for {series_ticker}: {e}")
            break

        raw_markets = data.get("markets", [])
        for m in raw_markets:
            markets.append(_parse_market_response(m))

        cursor = data.get("cursor")
        if not cursor or not raw_markets:
            break

    return markets


def discover_markets_for_stations(
    stations: list[str],
) -> dict[str, list[KalshiMarket]]:
    """Discover active markets grouped by station ICAO code.

    Args:
        stations: List of ICAO station codes (e.g., ["KNYC", "KMDW"]).

    Returns:
        Dict mapping station ICAO to list of active KalshiMarket objects.
    """
    from src.settlement.intelligence import TICKER_PREFIX_TO_ICAO

    # Build reverse mapping: ICAO -> list of prefixes
    icao_to_prefixes: dict[str, list[str]] = {}
    for prefix, icao in TICKER_PREFIX_TO_ICAO.items():
        if icao in stations:
            icao_to_prefixes.setdefault(icao, []).append(prefix)

    # Collect prefixes for requested stations
    prefixes_to_query: list[str] = []
    for station in stations:
        prefixes_to_query.extend(icao_to_prefixes.get(station, []))

    if not prefixes_to_query:
        logger.warning(f"No ticker prefixes found for stations: {stations}")
        return {s: [] for s in stations}

    # Discover all markets for those prefixes
    all_markets = discover_active_markets(series_prefixes=prefixes_to_query)

    # Group markets by station using ticker prefix matching
    # Kalshi tickers may have KX prefix: KXHIGHNY-26APR16-T85
    result: dict[str, list[KalshiMarket]] = {s: [] for s in stations}
    for market in all_markets:
        ticker_upper = market.ticker.upper()
        for prefix, icao in TICKER_PREFIX_TO_ICAO.items():
            if icao in stations and (
                ticker_upper.startswith(prefix)
                or ticker_upper.startswith(f"KX{prefix}")
            ):
                result[icao].append(market)
                break

    for station in stations:
        count = len(result[station])
        if count > 0:
            logger.info(f"Station {station}: {count} active markets")

    return result


# --- WebSocket Stream ---


class KalshiOrderbookStream:
    """WebSocket listener for real-time orderbook updates.

    Subscribes to orderbook changes for specified tickers and calls
    the callback function on every update.

    Usage:
        async def on_update(ticker: str, orderbook: Orderbook):
            print(f"{ticker}: mid={orderbook.mid_price}")

        stream = KalshiOrderbookStream(
            tickers=["HIGHNY-26APR16-T85"],
            callback=on_update,
        )
        await stream.connect()
        await stream.subscribe()
    """

    def __init__(
        self,
        tickers: list[str],
        callback: Callable,
    ):
        self.tickers = tickers
        self.callback = callback
        self._ws = None
        self._running = False

    async def connect(self) -> None:
        """Establish WebSocket connection with authentication."""
        import websockets

        timestamp_ms = int(time.time() * 1000)
        path = "/trade-api/ws/v2"
        signature = _sign_request(timestamp_ms, "GET", path)

        ws_url = (
            f"{settings.KALSHI_WS_URL}"
            f"?api_key={settings.KALSHI_API_KEY}"
            f"&signature={signature}"
            f"&timestamp={timestamp_ms}"
        )

        self._ws = await websockets.connect(ws_url)
        self._running = True
        logger.info("Connected to Kalshi WebSocket")

    async def subscribe(self) -> None:
        """Subscribe to orderbook channels and process messages."""
        if not self._ws:
            raise RuntimeError("Not connected. Call connect() first.")

        # Subscribe to each ticker
        for ticker in self.tickers:
            sub_msg = json.dumps(
                {
                    "id": int(time.time()),
                    "cmd": "subscribe",
                    "params": {"channels": ["orderbook_delta"], "market_ticker": ticker},
                }
            )
            await self._ws.send(sub_msg)
            logger.debug(f"Subscribed to orderbook for {ticker}")

        # Process incoming messages
        try:
            async for raw_msg in self._ws:
                if not self._running:
                    break

                try:
                    msg = json.loads(raw_msg)
                    await self._handle_message(msg)
                except json.JSONDecodeError:
                    logger.warning(f"Invalid JSON from WebSocket: {raw_msg[:200]}")
                except Exception as e:
                    logger.error(f"Error handling WebSocket message: {e}")

        except Exception as e:
            logger.error(f"WebSocket connection error: {e}")
            self._running = False

    async def _handle_message(self, msg: dict) -> None:
        """Parse WebSocket message and invoke callback with updated orderbook."""
        msg_type = msg.get("type", "")

        if msg_type == "orderbook_snapshot" or msg_type == "orderbook_delta":
            ticker = msg.get("msg", {}).get("market_ticker", "")
            if not ticker:
                return

            data = msg.get("msg", {})
            orderbook = Orderbook(
                ticker=ticker,
                timestamp=datetime.utcnow(),
                yes_bids=data.get("yes", []),
                yes_asks=data.get("no", []),
            )

            await self.callback(ticker, orderbook)

    async def disconnect(self) -> None:
        """Close the WebSocket connection."""
        self._running = False
        if self._ws:
            await self._ws.close()
            logger.info("Disconnected from Kalshi WebSocket")

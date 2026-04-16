"""
Order Executor — Sprint 9D.

Manages order lifecycle from sizing decision through execution on Kalshi.
Respects DRY_RUN mode: logs intended orders without calling the API.

Uses the Kalshi REST client from src/ingestion/kalshi.py for live orders.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from loguru import logger

from config.settings import settings
from src.ingestion.kalshi import (
    OrderResponse,
    place_order,
    cancel_order as kalshi_cancel_order,
)


@dataclass
class OrderResult:
    """Result of an order execution attempt.

    Attributes:
        order_id: The Kalshi order ID (or dry_run_ prefixed ID).
        ticker: Market ticker.
        side: "yes" or "no".
        contracts: Number of contracts.
        price_cents: Limit price in cents.
        status: "resting", "filled", "cancelled", "dry_run", or "error".
        is_dry_run: Whether this was a dry run.
        error: Error message if status is "error".
    """

    order_id: str = ""
    ticker: str = ""
    side: str = ""
    contracts: int = 0
    price_cents: int = 0
    status: str = ""
    is_dry_run: bool = False
    error: str = ""


class KalshiExecutor:
    """Executes orders on Kalshi with DRY_RUN safety.

    When dry_run=True (default), all methods log intended actions
    without calling the Kalshi API.

    Args:
        dry_run: Override DRY_RUN setting. Defaults to settings.DRY_RUN.
    """

    def __init__(self, dry_run: bool | None = None):
        self.dry_run = dry_run if dry_run is not None else settings.DRY_RUN

    def place_limit_order(
        self,
        ticker: str,
        side: str,
        contracts: int,
        limit_price_cents: int,
        expiration_seconds: int = 120,
    ) -> OrderResult:
        """Place a limit order on Kalshi.

        Args:
            ticker: Market ticker (e.g., "HIGHNY-26APR16-T85").
            side: "yes" or "no".
            contracts: Number of contracts to buy.
            limit_price_cents: Limit price in cents (1-99).
            expiration_seconds: Order TTL in seconds (default 120).

        Returns:
            OrderResult with execution details.
        """
        if contracts <= 0:
            return OrderResult(
                ticker=ticker,
                side=side,
                contracts=0,
                price_cents=limit_price_cents,
                status="error",
                error="contracts must be > 0",
            )

        if self.dry_run:
            order_id = f"dry_run_{int(time.time())}"
            logger.info(
                f"[DRY RUN] Would place: {side.upper()} {contracts}x "
                f"{ticker} @ {limit_price_cents}c (expires {expiration_seconds}s)"
            )
            return OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                contracts=contracts,
                price_cents=limit_price_cents,
                status="dry_run",
                is_dry_run=True,
            )

        try:
            response: OrderResponse = place_order(
                ticker=ticker,
                side=side,
                price_cents=limit_price_cents,
                contracts=contracts,
                order_type="limit",
            )
            return OrderResult(
                order_id=response.order_id,
                ticker=ticker,
                side=side,
                contracts=response.contracts,
                price_cents=response.price_cents,
                status=response.status,
                is_dry_run=response.is_dry_run,
            )
        except Exception as e:
            logger.error(f"Order placement failed: {e}")
            return OrderResult(
                ticker=ticker,
                side=side,
                contracts=contracts,
                price_cents=limit_price_cents,
                status="error",
                error=str(e),
            )

    def sell_position(
        self,
        ticker: str,
        side: str,
        contracts: int,
        limit_price_cents: int,
        expiration_seconds: int = 60,
    ) -> OrderResult:
        """Sell (exit) an existing position.

        Args:
            ticker: Market ticker.
            side: "yes" or "no" — the side we are selling.
            contracts: Number of contracts to sell.
            limit_price_cents: Limit price in cents (1-99).
            expiration_seconds: Order TTL in seconds (default 60).

        Returns:
            OrderResult with execution details.
        """
        if contracts <= 0:
            return OrderResult(
                ticker=ticker,
                side=side,
                contracts=0,
                price_cents=limit_price_cents,
                status="error",
                error="contracts must be > 0",
            )

        if self.dry_run:
            order_id = f"dry_run_sell_{int(time.time())}"
            logger.info(
                f"[DRY RUN] Would sell: {side.upper()} {contracts}x "
                f"{ticker} @ {limit_price_cents}c (expires {expiration_seconds}s)"
            )
            return OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                contracts=contracts,
                price_cents=limit_price_cents,
                status="dry_run",
                is_dry_run=True,
            )

        try:
            response: OrderResponse = place_order(
                ticker=ticker,
                side=side,
                price_cents=limit_price_cents,
                contracts=contracts,
                order_type="limit",
                action="sell",
            )
            return OrderResult(
                order_id=response.order_id,
                ticker=ticker,
                side=side,
                contracts=response.contracts,
                price_cents=response.price_cents,
                status=response.status,
                is_dry_run=response.is_dry_run,
            )
        except Exception as e:
            logger.error(f"Sell order failed: {e}")
            return OrderResult(
                ticker=ticker,
                side=side,
                contracts=contracts,
                price_cents=limit_price_cents,
                status="error",
                error=str(e),
            )

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a resting order.

        Args:
            order_id: The order ID to cancel.

        Returns:
            True if successfully cancelled (or dry_run).
        """
        if self.dry_run:
            logger.info(f"[DRY RUN] Would cancel order: {order_id}")
            return True

        return kalshi_cancel_order(order_id)

    def get_open_orders(self) -> list[dict]:
        """Fetch all open/resting orders.

        Returns:
            List of order dicts from Kalshi API. Empty list in dry_run mode.
        """
        if self.dry_run:
            logger.info("[DRY RUN] Would fetch open orders")
            return []

        try:
            from src.ingestion.kalshi import _request
            data = _request("GET", "/portfolio/orders", params={"status": "resting"})
            return data.get("orders", [])
        except Exception as e:
            logger.error(f"Failed to fetch open orders: {e}")
            return []

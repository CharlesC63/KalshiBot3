"""
Unit tests for the Order Executor — Sprint 9D.

Tests:
1. Dry run returns status="dry_run" without calling API
2. Cancel in dry run mode returns True
3. Get open orders in dry run returns empty list
4. Zero contracts returns error status
"""

from __future__ import annotations

import pytest

from src.execution.executor import KalshiExecutor, OrderResult


class TestExecutorDryRun:
    """Verify dry_run mode logs orders without calling Kalshi API."""

    def test_place_limit_order_dry_run(self):
        """place_limit_order should return status='dry_run' when dry_run=True."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.place_limit_order(
            ticker="HIGHNY-26APR16-T85",
            side="yes",
            contracts=5,
            limit_price_cents=42,
        )

        assert isinstance(result, OrderResult)
        assert result.status == "dry_run"
        assert result.is_dry_run is True
        assert result.ticker == "HIGHNY-26APR16-T85"
        assert result.side == "yes"
        assert result.contracts == 5
        assert result.price_cents == 42
        assert result.order_id.startswith("dry_run_")

    def test_place_limit_order_dry_run_no_side(self):
        """NO side should also work in dry run mode."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.place_limit_order(
            ticker="HIGHCHI-26APR16-T80",
            side="no",
            contracts=10,
            limit_price_cents=35,
        )

        assert result.status == "dry_run"
        assert result.side == "no"
        assert result.contracts == 10

    def test_cancel_order_dry_run(self):
        """cancel_order should return True in dry run mode."""
        executor = KalshiExecutor(dry_run=True)
        assert executor.cancel_order("some_order_id") is True

    def test_get_open_orders_dry_run(self):
        """get_open_orders should return empty list in dry run mode."""
        executor = KalshiExecutor(dry_run=True)
        orders = executor.get_open_orders()
        assert orders == []

    def test_zero_contracts_returns_error(self):
        """Placing an order with 0 contracts should return error status."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.place_limit_order(
            ticker="HIGHNY-T85",
            side="yes",
            contracts=0,
            limit_price_cents=42,
        )

        assert result.status == "error"
        assert result.contracts == 0
        assert "contracts must be > 0" in result.error

    def test_negative_contracts_returns_error(self):
        """Placing an order with negative contracts should return error status."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.place_limit_order(
            ticker="HIGHNY-T85",
            side="yes",
            contracts=-5,
            limit_price_cents=42,
        )

        assert result.status == "error"

    def test_expiration_passed_through(self):
        """Custom expiration_seconds should be accepted."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.place_limit_order(
            ticker="HIGHNY-T85",
            side="yes",
            contracts=3,
            limit_price_cents=50,
            expiration_seconds=300,
        )
        assert result.status == "dry_run"
        assert result.contracts == 3


class TestSellPositionDryRun:
    """Verify sell_position in dry_run mode."""

    def test_sell_yes_dry_run(self):
        """sell_position should return dry_run status for YES side."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.sell_position(
            ticker="HIGHNY-26APR16-T85",
            side="yes",
            contracts=5,
            limit_price_cents=55,
        )
        assert isinstance(result, OrderResult)
        assert result.status == "dry_run"
        assert result.is_dry_run is True
        assert result.ticker == "HIGHNY-26APR16-T85"
        assert result.side == "yes"
        assert result.contracts == 5
        assert result.price_cents == 55
        assert result.order_id.startswith("dry_run_sell_")

    def test_sell_no_dry_run(self):
        """sell_position should work for NO side in dry run."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.sell_position(
            ticker="HIGHCHI-26APR16-T80",
            side="no",
            contracts=10,
            limit_price_cents=40,
        )
        assert result.status == "dry_run"
        assert result.side == "no"
        assert result.contracts == 10
        assert result.price_cents == 40

    def test_sell_zero_contracts_returns_error(self):
        """Selling 0 contracts should return error."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.sell_position(
            ticker="HIGHNY-T85",
            side="yes",
            contracts=0,
            limit_price_cents=42,
        )
        assert result.status == "error"
        assert "contracts must be > 0" in result.error

    def test_sell_negative_contracts_returns_error(self):
        """Selling negative contracts should return error."""
        executor = KalshiExecutor(dry_run=True)
        result = executor.sell_position(
            ticker="HIGHNY-T85",
            side="yes",
            contracts=-3,
            limit_price_cents=42,
        )
        assert result.status == "error"

"""
Unit tests for the trade filter system.

Tests each filter layer independently and in combination.
"""

from __future__ import annotations

import pytest

from src.risk.trade_filter import (
    TradeFilter,
    FilterResult,
    KALSHI_TAKER_FEE,
    MIN_NET_EDGE,
    MAX_CONCURRENT_POSITIONS,
    MAX_BRACKETS_PER_CITY_DATE,
    MAX_COST_PER_CONTRACT,
    MIN_CONTRACTS,
)


class TestTradeFilterConstants:
    """Verify filter constants match the implementation plan."""

    def test_max_concurrent_positions(self):
        assert MAX_CONCURRENT_POSITIONS == 5

    def test_max_brackets_per_city_date(self):
        assert MAX_BRACKETS_PER_CITY_DATE == 3

    def test_max_cost_per_contract(self):
        assert MAX_COST_PER_CONTRACT == 85

    def test_min_contracts(self):
        assert MIN_CONTRACTS == 5


class TestFilterLayer1FeeAdjustedEdge:
    """Test Layer 1: Fee-adjusted edge gate."""

    def test_good_edge_passes(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,  # 12% raw, plenty of room after fees
            market_price_yes=0.50,
            bankroll_cents=14100,
        )
        assert result.passed is True

    def test_insufficient_edge_rejected(self):
        f = TradeFilter()
        # At 50c price, fee drag = 7% * 0.50 = 3.5%
        # Edge 5% - 3.5% = 1.5% < 3% min
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.05,
            market_price_yes=0.50,
            bankroll_cents=14100,
        )
        assert result.passed is False
        assert result.rejected_by == "fee_adjusted_edge"

    def test_edge_at_high_price_needs_less_raw(self):
        """At 80c YES, fee drag is only 1.4%, so smaller raw edge can pass."""
        f = TradeFilter()
        # Fee drag = 7% * min(0.80, 0.20) = 1.4%
        # Edge 5% - 1.4% = 3.6% > 3% min
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.05,
            market_price_yes=0.80,  # 80c, under 85c max cost
            bankroll_cents=14100,
        )
        assert result.passed is True

    def test_zero_edge_rejected(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.0,
            market_price_yes=0.50,
            bankroll_cents=14100,
        )
        assert result.passed is False
        assert result.rejected_by == "fee_adjusted_edge"


class TestFilterLayer2MaxConcurrentPositions:
    """Test Layer 2: Max concurrent positions."""

    def test_under_limit_passes(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            n_active_positions=3,
        )
        assert result.passed is True

    def test_at_limit_new_ticker_rejected(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            n_active_positions=5,
        )
        assert result.passed is False
        assert result.rejected_by == "max_concurrent_positions"

    def test_at_limit_existing_ticker_passes(self):
        """If we already hold the ticker, adding to it should be allowed."""
        f = TradeFilter()
        f.update_active_positions(
            active_tickers={"KXHIGHCHI-26APR16-B65", "A", "B", "C", "D"},
            active_cities={"CHI", "NY", "MIA", "LAX", "DEN"},
        )
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",  # Already held
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            n_active_positions=5,
        )
        # Uses n_active_positions=5 but ticker IS in active_tickers, so check
        # n_active_positions >= MAX but ticker not in active_tickers.
        # Since the ticker IS in active_tickers, it should still be rejected
        # because the count check uses n_active_positions not len of set.
        # But wait — the filter checks `ticker not in self._active_tickers`.
        # With n_active_positions override, it still uses self._active_tickers
        # for the "existing ticker" check.
        # n_active_positions=5 >= MAX=5, but ticker IS in active_tickers, so passes.
        assert result.passed is True


class TestFilterLayer3BracketLimit:
    """Test Layer 3: Per-city-date bracket limit."""

    def test_first_bracket_passes(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            city_date_brackets={},
        )
        assert result.passed is True

    def test_second_bracket_passes(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B70",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            city_date_brackets={"CHI:26APR16": 1},
        )
        assert result.passed is True

    def test_third_bracket_passes(self):
        """Third bracket now passes (limit raised to 3)."""
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B75",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            city_date_brackets={"CHI:26APR16": 2},
        )
        assert result.passed is True

    def test_fourth_bracket_rejected(self):
        """Fourth bracket should be rejected (limit is 3)."""
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B75",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            city_date_brackets={"CHI:26APR16": 3},
        )
        assert result.passed is False
        assert result.rejected_by == "bracket_limit"

    def test_different_date_passes(self):
        """Brackets on different dates don't interfere."""
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR17-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            city_date_brackets={"CHI:26APR16": 2},
        )
        assert result.passed is True


class TestFilterLayer4MaxCostPerContract:
    """Test Layer 4: Max cost per contract."""

    def test_cheap_contract_passes(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,  # 50c YES
            bankroll_cents=14100,
        )
        assert result.passed is True

    def test_expensive_yes_contract_rejected(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.90,  # 90c > 85c max
            bankroll_cents=14100,
        )
        assert result.passed is False
        assert result.rejected_by == "max_cost_per_contract"

    def test_expensive_no_contract_rejected(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="NO",
            raw_edge=0.12,
            market_price_yes=0.10,  # NO cost = 90c > 85c
            bankroll_cents=14100,
        )
        assert result.passed is False
        assert result.rejected_by == "max_cost_per_contract"

    def test_85c_contract_passes(self):
        """Boundary: exactly 85c should pass."""
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.85,  # 85c YES = exactly at limit
            bankroll_cents=14100,
        )
        assert result.passed is True


class TestFilterLayer5MinContracts:
    """Test Layer 5: Min contracts affordability check."""

    def test_affordable_min_contracts_passes(self):
        f = TradeFilter()
        # 5 contracts @ 50c = $2.50, which is < 5% of $141 ($7.05)
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
        )
        assert result.passed is True

    def test_unaffordable_min_contracts_rejected(self):
        f = TradeFilter()
        # 5 contracts @ 80c = $4.00, which is > 5% of $10 ($0.50)
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.80,
            bankroll_cents=1000,  # Only $10
        )
        assert result.passed is False
        assert result.rejected_by == "min_contracts_unaffordable"


class TestFilterCombined:
    """Test multiple filter layers in combination."""

    def test_all_layers_pass(self):
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.12,
            market_price_yes=0.50,
            bankroll_cents=14100,
            city_date_brackets={},
            n_active_positions=2,
        )
        assert result.passed is True
        assert result.rejected_by == ""

    def test_first_failing_layer_wins(self):
        """Edge fails first, so we get edge rejection not position rejection."""
        f = TradeFilter()
        result = f.filter(
            ticker="KXHIGHCHI-26APR16-B65",
            city="CHI",
            side="YES",
            raw_edge=0.01,  # Fails edge gate
            market_price_yes=0.50,
            bankroll_cents=14100,
            n_active_positions=10,  # Would also fail positions
        )
        assert result.passed is False
        assert result.rejected_by == "fee_adjusted_edge"

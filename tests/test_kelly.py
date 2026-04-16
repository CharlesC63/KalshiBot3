"""
Unit tests for Kelly criterion math — Sprint 6/8.

These tests verify both the standalone Kelly formula AND the full KellySizer class
with risk controls. The math must be correct before any money flows.

Kelly formula for binary prediction markets:
    f* = (p - c) / (1 - c)
where p = true probability of YES, c = market price of YES (in [0, 1]).

Quarter-Kelly: f = f* / 4
"""

from __future__ import annotations

import pytest

from src.sizing.kelly import KellySizer, BetOpportunity, SizedOrder


# --- Standalone formula helpers (kept for backward compat with Sprint 4 tests) ---


def kelly_fraction(p_yes: float, market_price: float) -> float:
    """Raw full-Kelly fraction for a YES bet."""
    if market_price <= 0 or market_price >= 1:
        return 0.0
    f = (p_yes - market_price) / (1.0 - market_price)
    return f


def kelly_fraction_no(p_yes: float, market_price: float) -> float:
    """Raw full-Kelly fraction for a NO bet (buying NO at 1 - market_price)."""
    p_no = 1.0 - p_yes
    no_price = 1.0 - market_price
    if no_price <= 0 or no_price >= 1:
        return 0.0
    f = (p_no - no_price) / (1.0 - no_price)
    return f


# --- Formula tests (from Sprint 4, preserved) ---


class TestKellyPositiveEdge:
    """When our model says p=0.55 and market is at 0.42, we should bet YES."""

    def test_positive_edge_yes(self):
        f = kelly_fraction(p_yes=0.55, market_price=0.42)
        assert f > 0, "Should have positive Kelly fraction for YES"

    def test_edge_magnitude(self):
        f = kelly_fraction(p_yes=0.55, market_price=0.42)
        # f* = (0.55 - 0.42) / (1 - 0.42) = 0.13 / 0.58 ≈ 0.2241
        assert abs(f - 0.13 / 0.58) < 1e-10


class TestKellyNegativeEdge:
    """When p=0.40 and market is at 0.42, YES bet is negative but NO bet is positive."""

    def test_no_yes_edge(self):
        f = kelly_fraction(p_yes=0.40, market_price=0.42)
        assert f < 0, "YES Kelly should be negative (market overpriced)"

    def test_positive_no_edge(self):
        f = kelly_fraction_no(p_yes=0.40, market_price=0.42)
        # NO bet: p_no=0.60, no_price=0.58, f=(0.60-0.58)/(1-0.58)=0.02/0.42≈0.0476
        assert f > 0, "Should have positive Kelly fraction for NO bet"


class TestKellyBreakeven:
    """When p equals market price, there's no edge and Kelly should be zero."""

    def test_breakeven(self):
        f = kelly_fraction(p_yes=0.42, market_price=0.42)
        assert abs(f) < 1e-10, "Kelly fraction should be 0 at breakeven"

    def test_breakeven_no(self):
        f = kelly_fraction_no(p_yes=0.42, market_price=0.42)
        assert abs(f) < 1e-10, "NO Kelly fraction should be 0 at breakeven"


class TestKellyFractionScaling:
    """Quarter-Kelly should be exactly 25% of full Kelly."""

    def test_quarter_kelly(self):
        full = kelly_fraction(p_yes=0.55, market_price=0.42)
        quarter = full * 0.25
        assert abs(quarter - full / 4) < 1e-15


class TestKellyRiskCap:
    """Verify that the 2% max single bet hard limit fires correctly."""

    def test_risk_cap_applied(self):
        max_bet_pct = 0.02
        bankroll = 10_000.0
        f = kelly_fraction(p_yes=0.80, market_price=0.42)
        quarter_f = f * 0.25
        # With a huge edge, Kelly suggests a large fraction
        raw_dollars = quarter_f * bankroll
        capped = min(raw_dollars, bankroll * max_bet_pct)
        assert capped <= bankroll * max_bet_pct
        assert capped == bankroll * max_bet_pct  # Should be capped, not raw

    def test_small_edge_not_capped(self):
        max_bet_pct = 0.02
        bankroll = 10_000.0
        f = kelly_fraction(p_yes=0.44, market_price=0.42)
        quarter_f = f * 0.25
        raw_dollars = quarter_f * bankroll
        capped = min(raw_dollars, bankroll * max_bet_pct)
        assert raw_dollars < bankroll * max_bet_pct, "Small edge should not hit cap"
        assert abs(capped - raw_dollars) < 1e-10


class TestKellyEdgeCases:
    """Boundary conditions for the Kelly formula."""

    def test_certain_outcome(self):
        """p=1.0 should give maximum bet."""
        f = kelly_fraction(p_yes=1.0, market_price=0.50)
        assert f == 1.0

    def test_impossible_outcome(self):
        """p=0.0 should give maximally negative fraction (don't bet YES)."""
        f = kelly_fraction(p_yes=0.0, market_price=0.50)
        assert f == -1.0

    def test_zero_price(self):
        """Market price 0 is degenerate."""
        f = kelly_fraction(p_yes=0.50, market_price=0.0)
        assert f == 0.0

    def test_one_price(self):
        """Market price 1.0 is degenerate."""
        f = kelly_fraction(p_yes=0.50, market_price=1.0)
        assert f == 0.0


# --- KellySizer class tests (Sprint 6/8) ---


class TestKellySizerPositiveEdge:
    """Test the KellySizer class with positive edge."""

    def test_yes_bet_detected(self):
        sizer = KellySizer()
        result = sizer.compute_single_bet_kelly(p_yes=0.55, market_price_yes=0.42)
        assert result.best_side == "YES"
        assert result.best_f > 0
        assert result.edge_cents > 0

    def test_yes_kelly_fraction(self):
        sizer = KellySizer()
        result = sizer.compute_single_bet_kelly(
            p_yes=0.55, market_price_yes=0.42, kelly_fraction=0.25,
        )
        # Fee-aware Kelly: net_win = (1-0.42)*(1-0.07) = 0.5394
        # Full Kelly: (0.55*0.5394 - 0.45*0.42) / 0.5394
        fee_rate = 0.07
        net_win = (1.0 - 0.42) * (1.0 - fee_rate)
        expected_full = (0.55 * net_win - 0.45 * 0.42) / net_win
        expected_quarter = expected_full * 0.25
        assert abs(result.f_yes - expected_quarter) < 1e-10
        assert abs(result.best_f - expected_quarter) < 1e-10


class TestKellySizerNegativeEdge:
    """Test the KellySizer with edge on NO side."""

    def test_no_bet_detected(self):
        sizer = KellySizer()
        result = sizer.compute_single_bet_kelly(p_yes=0.40, market_price_yes=0.42)
        assert result.best_side == "NO"
        assert result.best_f > 0

    def test_no_edge_cents(self):
        sizer = KellySizer()
        result = sizer.compute_single_bet_kelly(p_yes=0.40, market_price_yes=0.42)
        # Fee-aware edge for NO bet: p_no=0.60, cost_no=0.58, net_win_no=0.42*0.93=0.3906
        # edge = (p_no * net_win_no - p_yes * cost_no) * 100
        fee_rate = 0.07
        net_win_no = 0.42 * (1.0 - fee_rate)
        expected_edge = (0.60 * net_win_no - 0.40 * 0.58) * 100.0
        assert abs(result.edge_cents - expected_edge) < 1e-10


class TestKellySizerBreakeven:
    """Test that breakeven gives PASS."""

    def test_breakeven_pass(self):
        sizer = KellySizer()
        result = sizer.compute_single_bet_kelly(p_yes=0.42, market_price_yes=0.42)
        assert result.best_side == "PASS"
        assert result.best_f == 0.0
        assert result.edge_cents == 0.0


class TestKellySizerFraction:
    """Verify quarter-Kelly is exactly 25% of full Kelly (fee-aware)."""

    def test_fraction_scaling(self):
        sizer = KellySizer()
        full = sizer.compute_single_bet_kelly(
            p_yes=0.55, market_price_yes=0.42, kelly_fraction=1.0,
        )
        quarter = sizer.compute_single_bet_kelly(
            p_yes=0.55, market_price_yes=0.42, kelly_fraction=0.25,
        )
        # Fraction scaling still holds since kelly_fraction is a linear multiplier
        assert abs(quarter.f_yes - full.f_yes * 0.25) < 1e-10
        assert abs(quarter.best_f - full.best_f * 0.25) < 1e-10


class TestKellySizerRiskControls:
    """Test risk control application via KellySizer.apply_risk_controls."""

    def test_max_single_bet_cap(self):
        """Verify 7% max single bet hard limit fires."""
        sizer = KellySizer()
        # Create an order that would be too large
        order = SizedOrder(
            ticker="HIGHNY-T85",
            side="YES",
            price_cents=42,
            contracts=200,  # 200 * 42c = $84, way over 7% of $1000
            expected_edge_cents=5.0,
            kelly_fraction=0.10,
        )
        result = sizer.apply_risk_controls(order, bankroll=1000.0, current_exposure=0.0)

        # 7% of $1000 = $70, at 42c/contract => max 166 contracts
        max_contracts = int(70.0 * 100 / 42)  # = 166
        assert result.contracts <= max_contracts
        assert any("CAPPED" in r for r in result.risk_controls_applied)

    def test_min_edge_blocking(self):
        """Edge below 3c should block the order."""
        sizer = KellySizer()
        order = SizedOrder(
            ticker="HIGHNY-T85",
            side="YES",
            price_cents=42,
            contracts=10,
            expected_edge_cents=1.5,  # Below 3c minimum
            kelly_fraction=0.01,
        )
        result = sizer.apply_risk_controls(order, bankroll=10000.0, current_exposure=0.0)
        assert result.contracts == 0
        assert any("BLOCKED" in r for r in result.risk_controls_applied)

    def test_max_spread_blocking(self):
        """Spread > 8c should block the order."""
        sizer = KellySizer()
        order = SizedOrder(
            ticker="HIGHNY-T85",
            side="YES",
            price_cents=42,
            contracts=10,
            expected_edge_cents=5.0,
            kelly_fraction=0.05,
        )
        result = sizer.apply_risk_controls(
            order, bankroll=10000.0, current_exposure=0.0, spread_cents=12.0,
        )
        assert result.contracts == 0
        assert any("spread" in r.lower() for r in result.risk_controls_applied)

    def test_portfolio_exposure_cap(self):
        """Total exposure > 70% should cap additional orders."""
        sizer = KellySizer()
        order = SizedOrder(
            ticker="HIGHNY-T85",
            side="YES",
            price_cents=50,
            contracts=100,  # 100 * 50c = $50 order
            expected_edge_cents=5.0,
            kelly_fraction=0.05,
        )
        # Already at 69.8% exposure ($6980 of $10000), trying to add $50 more
        # Max total = $7000, remaining = $20
        # remaining * 100 / price_cents = 20 * 100 / 50 = 40 contracts
        # 40 contracts * 50c = $20 <= $20 remaining. Correct.
        result = sizer.apply_risk_controls(
            order, bankroll=10000.0, current_exposure=6980.0,
        )
        assert result.contracts == 25  # $20 remaining / $0.50 = 40, but capped at MAX_CONTRACTS=25
        assert result.contracts < 100  # Was reduced from original 100
        assert any("portfolio" in r.lower() for r in result.risk_controls_applied)

    def test_max_contracts_cap(self):
        """Orders > MAX_CONTRACTS should be capped."""
        sizer = KellySizer()
        order = SizedOrder(
            ticker="HIGHNY-T85",
            side="YES",
            price_cents=5,
            contracts=500,
            expected_edge_cents=5.0,
            kelly_fraction=0.05,
        )
        result = sizer.apply_risk_controls(
            order, bankroll=1000000.0, current_exposure=0.0,
        )
        assert result.contracts <= sizer.MAX_CONTRACTS

    def test_small_edge_not_capped(self):
        """Small legitimate orders should pass through without capping."""
        sizer = KellySizer()
        order = SizedOrder(
            ticker="HIGHNY-T85",
            side="YES",
            price_cents=42,
            contracts=5,
            expected_edge_cents=5.0,
            kelly_fraction=0.01,
        )
        result = sizer.apply_risk_controls(
            order, bankroll=100000.0, current_exposure=0.0,
        )
        assert result.contracts == 5
        assert not any("CAPPED" in r for r in result.risk_controls_applied)
        assert not any("BLOCKED" in r for r in result.risk_controls_applied)


class TestAlphaBlendedKelly:
    """Test that alpha edge blending adjusts p_yes before Kelly sizing.

    The orchestrator applies: p_adjusted = p_model + 0.3 * alpha_edge
    Then passes p_adjusted to Kelly. These tests verify the math.
    """

    def test_alpha_blend_increases_p_yes(self):
        """Positive alpha edge should increase p_adjusted and favour YES."""
        sizer = KellySizer()
        p_model = 0.50
        alpha_edge = 0.10
        alpha_weight = 0.3
        p_adjusted = max(0.01, min(0.99, p_model + alpha_weight * alpha_edge))
        assert p_adjusted == pytest.approx(0.53, abs=0.001)

        result = sizer.compute_single_bet_kelly(
            p_yes=p_adjusted, market_price_yes=0.50
        )
        # With p=0.53 vs market=0.50, should have YES edge
        assert result.best_side == "YES"
        assert result.edge_cents > 0

    def test_alpha_blend_decreases_p_yes(self):
        """Negative alpha edge should decrease p_adjusted and favour NO."""
        sizer = KellySizer()
        p_model = 0.50
        alpha_edge = -0.10
        alpha_weight = 0.3
        p_adjusted = max(0.01, min(0.99, p_model + alpha_weight * alpha_edge))
        assert p_adjusted == pytest.approx(0.47, abs=0.001)

        result = sizer.compute_single_bet_kelly(
            p_yes=p_adjusted, market_price_yes=0.50
        )
        assert result.best_side == "NO"
        assert result.edge_cents > 0

    def test_alpha_blend_clamped_high(self):
        """p_adjusted should be clamped to [0.01, 0.99]."""
        p_model = 0.95
        alpha_edge = 0.30
        alpha_weight = 0.3
        p_adjusted = max(0.01, min(0.99, p_model + alpha_weight * alpha_edge))
        assert p_adjusted == 0.99

    def test_alpha_blend_clamped_low(self):
        """p_adjusted should be clamped to [0.01, 0.99]."""
        p_model = 0.05
        alpha_edge = -0.30
        alpha_weight = 0.3
        p_adjusted = max(0.01, min(0.99, p_model + alpha_weight * alpha_edge))
        assert p_adjusted == 0.01

    def test_alpha_blend_zero_edge_no_change(self):
        """Zero alpha edge should not modify p_yes."""
        p_model = 0.55
        alpha_edge = 0.0
        alpha_weight = 0.3
        p_adjusted = max(0.01, min(0.99, p_model + alpha_weight * alpha_edge))
        assert p_adjusted == pytest.approx(0.55)

    def test_alpha_blend_affects_kelly_fraction(self):
        """Alpha blend should produce different Kelly fractions than raw p_yes."""
        sizer = KellySizer()
        raw_result = sizer.compute_single_bet_kelly(
            p_yes=0.55, market_price_yes=0.42
        )
        blended_result = sizer.compute_single_bet_kelly(
            p_yes=0.55 + 0.3 * 0.08, market_price_yes=0.42  # p_adjusted=0.574
        )
        # Blended should have more YES edge
        assert blended_result.f_yes > raw_result.f_yes
        assert blended_result.edge_cents > raw_result.edge_cents

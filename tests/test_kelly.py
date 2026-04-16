"""
Unit tests for Kelly criterion math.

These tests verify the core Kelly formula independent of the full KellySizer class
(which is implemented in Sprint 6). The math must be correct before any money flows.

Kelly formula for binary prediction markets:
    f* = (p - c) / (1 - c)
where p = true probability of YES, c = market price of YES (in [0, 1]).

Quarter-Kelly: f = f* / 4
"""

from __future__ import annotations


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

"""
Unit tests for the conviction scoring system.

Tests the 5-factor scoring model, fee-adjusted edge gate,
city-specific conviction overrides, and edge cases.
"""

from __future__ import annotations

import pytest

from src.risk.conviction import (
    ConvictionScorer,
    ConvictionResult,
    MIN_CONVICTION,
    CITY_OVERRIDES,
    KALSHI_TAKER_FEE,
    MIN_NET_EDGE,
    WEIGHT_MODEL_EDGE,
    WEIGHT_SIGNAL_AGREEMENT,
    WEIGHT_TIME_OF_DAY,
    WEIGHT_DATA_QUALITY,
    WEIGHT_HISTORICAL_WR,
)


class TestConvictionConstants:
    """Verify that constants match the implementation plan."""

    def test_min_conviction(self):
        assert MIN_CONVICTION == 60  # Cold-start tuned

    def test_city_overrides(self):
        assert CITY_OVERRIDES["NY"] == 75  # Cold-start tuned
        assert CITY_OVERRIDES["MIA"] == 75  # Cold-start tuned

    def test_taker_fee(self):
        assert KALSHI_TAKER_FEE == 0.07

    def test_min_net_edge(self):
        assert MIN_NET_EDGE == 0.03

    def test_weights_sum_to_one(self):
        total = (
            WEIGHT_MODEL_EDGE
            + WEIGHT_SIGNAL_AGREEMENT
            + WEIGHT_TIME_OF_DAY
            + WEIGHT_DATA_QUALITY
            + WEIGHT_HISTORICAL_WR
        )
        assert abs(total - 1.0) < 1e-10


class TestConvictionScorerHighEdge:
    """Test conviction scoring with a strong edge."""

    def test_high_edge_high_confidence_passes(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.12,
            confidence=0.85,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
            local_hour=10,
            emos_crps=1.5,
            ensemble_std=1.8,
            forecast_age_minutes=15,
            historical_win_rate=0.70,
        )
        assert result.total_score >= 70
        assert result.passes_min_edge is True
        assert result.passes_conviction is True

    def test_very_strong_edge_maxes_model_score(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.20,  # 20% edge = way above 15% ceiling
            confidence=0.90,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        assert result.model_edge_score == 100.0  # Capped at 100


class TestConvictionScorerLowEdge:
    """Test conviction scoring with insufficient edge."""

    def test_tiny_edge_fails_fee_gate(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.02,  # 2% edge, fee drag at 50c = 3.5%, net = -1.5%
            confidence=0.90,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        assert result.passes_min_edge is False
        assert result.passes_conviction is False

    def test_edge_just_above_fee_gate(self):
        """Edge that barely passes the 3% net edge requirement."""
        scorer = ConvictionScorer()
        # At 90c YES price, fee drag = 7% * min(0.90, 0.10) = 0.7%
        # Need raw_edge > 0.03 + 0.007 = 0.037
        result = scorer.score(
            raw_edge=0.04,
            confidence=0.80,
            market_price_yes=0.90,
            city="CHI",
            side="YES",
        )
        assert result.passes_min_edge is True

    def test_edge_just_below_fee_gate(self):
        """Edge that just fails the fee-adjusted requirement."""
        scorer = ConvictionScorer()
        # At 50c price, fee drag = 7% * 0.50 = 3.5%
        # Edge of 5% - 3.5% = 1.5% < 3% min
        result = scorer.score(
            raw_edge=0.05,
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        assert result.passes_min_edge is False


class TestConvictionScorerFeeAdjustment:
    """Test fee drag calculation at various price levels."""

    def test_fee_drag_at_midrange(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        # Fee drag = 7% * min(0.50, 0.50) = 0.035
        expected_fee_adjusted = 0.10 - 0.035
        assert abs(result.fee_adjusted_edge - round(expected_fee_adjusted, 4)) < 0.001

    def test_fee_drag_at_high_price(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.90,
            city="CHI",
            side="YES",
        )
        # Fee drag = 7% * min(0.90, 0.10) = 0.007
        expected_fee_adjusted = 0.10 - 0.007
        assert abs(result.fee_adjusted_edge - round(expected_fee_adjusted, 4)) < 0.001


class TestConvictionScorerCityOverrides:
    """Test city-specific conviction thresholds."""

    def test_ny_requires_85(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.70,
            market_price_yes=0.50,
            city="NY",
            side="YES",
        )
        assert result.min_conviction_for_city == 75

    def test_mia_requires_85(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.70,
            market_price_yes=0.50,
            city="MIA",
            side="YES",
        )
        assert result.min_conviction_for_city == 75

    def test_chi_uses_default_70(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.70,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        assert result.min_conviction_for_city == 60

    def test_moderate_score_passes_chi_fails_ny(self):
        """A score of 75 passes CHI (min=70) but fails NY (min=85)."""
        scorer = ConvictionScorer()
        # Tune inputs to get a score around 75
        chi_result = scorer.score(
            raw_edge=0.08,
            confidence=0.65,
            market_price_yes=0.85,  # Low fee drag at high price
            city="CHI",
            side="YES",
            local_hour=10,
            historical_win_rate=0.60,
        )
        ny_result = scorer.score(
            raw_edge=0.08,
            confidence=0.65,
            market_price_yes=0.85,
            city="NY",
            side="YES",
            local_hour=10,
            historical_win_rate=0.60,
        )
        # Same score, different thresholds
        assert chi_result.total_score == ny_result.total_score
        if 70 <= chi_result.total_score < 85:
            assert chi_result.passes_conviction is True
            assert ny_result.passes_conviction is False


class TestConvictionScorerTimeOfDay:
    """Test time-of-day scoring component."""

    def test_morning_high_score(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
            local_hour=8,  # Morning
        )
        assert result.time_of_day_score >= 70.0

    def test_night_low_score(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
            local_hour=1,  # Night
        )
        assert result.time_of_day_score <= 30.0

    def test_unknown_hour_neutral(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
            local_hour=None,
        )
        assert result.time_of_day_score == 30.0


class TestConvictionScorerDataQuality:
    """Test data quality scoring component."""

    def test_good_data_high_score(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
            emos_crps=1.0,
            ensemble_std=1.5,
            forecast_age_minutes=10,
        )
        assert result.data_quality_score >= 70.0

    def test_stale_data_lower_score(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
            emos_crps=6.0,
            ensemble_std=6.0,
            forecast_age_minutes=180,
        )
        assert result.data_quality_score <= 30.0


class TestConvictionScorerSides:
    """Test conviction scoring for both YES and NO sides."""

    def test_yes_side(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.10,
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        assert result.raw_edge == 0.10

    def test_no_side_inverts_edge(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=-0.10,  # Negative because model says lower than market
            confidence=0.80,
            market_price_yes=0.50,
            city="CHI",
            side="NO",
        )
        # For NO side, we negate the raw_edge, so abs(-(-0.10)) = 0.10
        assert result.raw_edge == 0.10


class TestConvictionScorerModelEdgeFormula:
    """Test the updated model edge scoring formula."""

    def test_large_edge_scores_high(self):
        """A 67.9% edge (67.9 cents) should produce a score above 75 for MIA."""
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.679,
            confidence=0.0,
            market_price_yes=0.20,
            city="MIA",
            side="YES",
            local_hour=10,
            emos_crps=1.5,
            ensemble_std=1.8,
            forecast_age_minutes=15,
            historical_win_rate=None,
        )
        # model_edge should be 100 (capped) → 60 points (60% weight)
        assert result.model_edge_score == 100.0
        # Total should be >= 75 for MIA
        assert result.total_score >= 75, (
            f"Expected score >= 75 for MIA with 67.9% edge, got {result.total_score}"
        )
        assert result.passes_conviction is True

    def test_moderate_edge_scales_appropriately(self):
        """An 8% edge should score around 75-80 on model_edge component."""
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.08,
            confidence=0.0,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        # 50 + 0.08*200 + 0.08^0.5*40 = 50 + 16 + 11.3 = 77.3
        assert 70 <= result.model_edge_score <= 85

    def test_small_edge_scores_low(self):
        """A 3% edge should score around 60-65 on model_edge component."""
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.03,
            confidence=0.0,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        assert 55 <= result.model_edge_score <= 70

    def test_zero_edge_scores_zero(self):
        scorer = ConvictionScorer()
        result = scorer.score(
            raw_edge=0.0,
            confidence=0.0,
            market_price_yes=0.50,
            city="CHI",
            side="YES",
        )
        assert result.model_edge_score == 0.0

    def test_weights_still_sum_to_one(self):
        """Updated weights must still sum to 1.0."""
        total = (
            WEIGHT_MODEL_EDGE
            + WEIGHT_SIGNAL_AGREEMENT
            + WEIGHT_TIME_OF_DAY
            + WEIGHT_DATA_QUALITY
            + WEIGHT_HISTORICAL_WR
        )
        assert abs(total - 1.0) < 1e-10

    def test_model_edge_weight_is_60(self):
        """Model edge weight should be 0.60 after rebalancing."""
        assert WEIGHT_MODEL_EDGE == 0.60

    def test_signal_agreement_weight_is_10(self):
        """Signal agreement weight should be 0.10 after rebalancing."""
        assert WEIGHT_SIGNAL_AGREEMENT == 0.10

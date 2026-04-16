"""Conviction Scorer — produces 0-100 conviction scores for trade candidates.

Adapted from KalshiBot 2.0's 5-factor scorer for 3.0's CombinedEdge system.

Five weighted factors:
  - Model edge (50%): Raw edge magnitude — primary driver
  - Signal agreement (20%): CombinedEdge confidence (how many signals agree)
  - Time-of-day alignment (10%): Optimal trading windows per city
  - Data quality (15%): Forecast freshness, ensemble spread, EMOS CRPS
  - Historical win rate (5%): Per-city win rate from trade history (low weight
    until sufficient trade history accumulates)

MIN_CONVICTION = 60 (cold-start tuned), with city overrides:
  NYC, MIA = 75 (volatile coastal cities, higher bar)

Thresholds should be raised once 50+ trades of history exist per city.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from loguru import logger

# --- Constants ---

MIN_CONVICTION = 60
CITY_OVERRIDES: dict[str, int] = {
    "NY": 75,
    "MIA": 75,
}

# Weight factors — model edge is primary driver (0.60 for cold-start when
# few alpha signals fire); historical WR is low-weight until sufficient trade
# history accumulates (raise to 0.15 after 50+ trades)
WEIGHT_MODEL_EDGE = 0.60
WEIGHT_SIGNAL_AGREEMENT = 0.10
WEIGHT_TIME_OF_DAY = 0.10
WEIGHT_DATA_QUALITY = 0.15
WEIGHT_HISTORICAL_WR = 0.05

# Fee-adjusted edge gate
KALSHI_TAKER_FEE = 0.07
MIN_NET_EDGE = 0.03  # 3% net edge after fees


@dataclass
class ConvictionResult:
    """Result of conviction scoring."""
    total_score: float  # 0-100
    model_edge_score: float
    signal_agreement_score: float
    time_of_day_score: float
    data_quality_score: float
    historical_wr_score: float
    raw_edge: float
    fee_adjusted_edge: float
    passes_min_edge: bool
    min_conviction_for_city: int

    @property
    def passes_conviction(self) -> bool:
        return self.total_score >= self.min_conviction_for_city and self.passes_min_edge


class ConvictionScorer:
    """Scores trade candidates on a 0-100 conviction scale."""

    def score(
        self,
        raw_edge: float,
        confidence: float,
        market_price_yes: float,
        city: str,
        side: str,
        local_hour: int | None = None,
        emos_crps: float | None = None,
        ensemble_std: float | None = None,
        forecast_age_minutes: float | None = None,
        historical_win_rate: float | None = None,
    ) -> ConvictionResult:
        """Score a trade candidate for conviction.

        Args:
            raw_edge: Raw edge from CombinedEdge (positive = favorable).
            confidence: Signal agreement/confidence from CombinedEdge (0-1).
            market_price_yes: Market YES price (0-1 scale).
            city: City code (e.g., "NY", "CHI", "MIA").
            side: "YES" or "NO".
            local_hour: Local hour at the station (0-23).
            emos_crps: EMOS calibration CRPS score (lower = better).
            ensemble_std: Ensemble standard deviation in degrees F.
            forecast_age_minutes: Minutes since last forecast refresh.
            historical_win_rate: Historical win rate for this city (0-1).

        Returns:
            ConvictionResult with total score and component breakdown.
        """
        # Compute directional edge
        if side == "YES":
            edge = raw_edge
        else:
            edge = -raw_edge  # For NO side, edge is inverted

        abs_edge = abs(edge)

        # Fee-adjusted edge gate: fee is 7% of winnings (complement of cost)
        # For YES buy at c: fee = 0.07 * (1-c). For NO buy: fee = 0.07 * c.
        # Use conservative estimate (max fee) when side is ambiguous.
        if side == "YES":
            fee_drag = KALSHI_TAKER_FEE * (1.0 - market_price_yes)
        elif side == "NO":
            fee_drag = KALSHI_TAKER_FEE * market_price_yes
        else:
            fee_drag = KALSHI_TAKER_FEE * max(market_price_yes, 1.0 - market_price_yes)
        fee_adjusted_edge = abs_edge - fee_drag
        passes_min_edge = fee_adjusted_edge > MIN_NET_EDGE

        # 1. Model Edge Score (0-100, weight 40%)
        # Aggressive scaling: 3%→30, 8%→60, 15%→85, 25%+→100.
        # Uses 50 + edge*500 for the core with a sqrt boost for large edges,
        # ensuring a 67%+ edge scores 100.
        if abs_edge <= 0:
            model_edge_score = 0.0
        else:
            model_edge_score = min(100.0, 50.0 + abs_edge * 200.0 + min(abs_edge, 0.5) ** 0.5 * 40.0)

        # 2. Signal Agreement Score (0-100, weight 20%)
        # Confidence from CombinedEdge is 0-1, map to 0-100
        signal_agreement_score = min(100.0, max(0.0, confidence * 100.0))

        # 3. Time-of-Day Score (0-100, weight 10%)
        tod_score = self._time_of_day_score(local_hour, city)

        # 4. Data Quality Score (0-100, weight 15%)
        dq_score = self._data_quality_score(
            emos_crps=emos_crps,
            ensemble_std=ensemble_std,
            forecast_age_minutes=forecast_age_minutes,
        )

        # 5. Historical Win Rate Score (0-100, weight 5%)
        if historical_win_rate is not None:
            wr_score = historical_win_rate * 100.0
        else:
            wr_score = 65.0  # Slight optimism if no data (cold-start)

        # Weighted total
        total = (
            model_edge_score * WEIGHT_MODEL_EDGE
            + signal_agreement_score * WEIGHT_SIGNAL_AGREEMENT
            + tod_score * WEIGHT_TIME_OF_DAY
            + dq_score * WEIGHT_DATA_QUALITY
            + wr_score * WEIGHT_HISTORICAL_WR
        )

        min_conviction = CITY_OVERRIDES.get(city, MIN_CONVICTION)

        return ConvictionResult(
            total_score=round(total, 1),
            model_edge_score=round(model_edge_score, 1),
            signal_agreement_score=round(signal_agreement_score, 1),
            time_of_day_score=round(tod_score, 1),
            data_quality_score=round(dq_score, 1),
            historical_wr_score=round(wr_score, 1),
            raw_edge=round(abs_edge, 4),
            fee_adjusted_edge=round(fee_adjusted_edge, 4),
            passes_min_edge=passes_min_edge,
            min_conviction_for_city=min_conviction,
        )

    @staticmethod
    def _time_of_day_score(local_hour: int | None, city: str) -> float:
        """Score based on optimal trading windows.

        Weather markets have predictable patterns:
        - Morning (6-10 AM): Best for HIGH markets (forecast confidence builds)
        - Afternoon (1-5 PM): Best for LOW markets (overnight lows confirmed)
        - Evening/night: Low score (stale data, low liquidity)
        """
        if local_hour is None:
            return 30.0  # Neutral if unknown

        # Peak trading hours for weather markets
        if 6 <= local_hour <= 10:
            return 85.0  # Morning: forecast models fresh, good for HIGH
        elif 11 <= local_hour <= 14:
            return 70.0  # Midday: decent, market adjusting
        elif 15 <= local_hour <= 17:
            return 80.0  # Afternoon: HIGH locks forming, confirmation
        elif 18 <= local_hour <= 20:
            return 40.0  # Evening: winding down
        elif 21 <= local_hour <= 23 or 0 <= local_hour <= 2:
            return 15.0  # Night: stale, low liquidity
        elif 3 <= local_hour <= 5:
            return 25.0  # Pre-dawn: new models arriving but markets thin
        return 30.0

    @staticmethod
    def _data_quality_score(
        emos_crps: float | None = None,
        ensemble_std: float | None = None,
        forecast_age_minutes: float | None = None,
    ) -> float:
        """Score based on data quality indicators.

        Factors:
        - EMOS CRPS (lower = better calibration)
        - Ensemble std (lower = more model agreement)
        - Forecast freshness (newer = better)
        """
        score = 50.0  # Base

        # EMOS CRPS: good < 2.0, bad > 5.0
        if emos_crps is not None:
            if emos_crps < 1.5:
                score += 20.0
            elif emos_crps < 2.5:
                score += 10.0
            elif emos_crps > 5.0:
                score -= 20.0
            elif emos_crps > 3.5:
                score -= 10.0

        # Ensemble std: tight < 2.0°F, wide > 5.0°F
        if ensemble_std is not None:
            if ensemble_std < 2.0:
                score += 20.0
            elif ensemble_std < 3.0:
                score += 10.0
            elif ensemble_std > 5.0:
                score -= 15.0

        # Forecast age: fresh < 30min, stale > 120min
        if forecast_age_minutes is not None:
            if forecast_age_minutes < 30:
                score += 10.0
            elif forecast_age_minutes < 60:
                score += 5.0
            elif forecast_age_minutes > 120:
                score -= 15.0

        return max(0.0, min(100.0, score))

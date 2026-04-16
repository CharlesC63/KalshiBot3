"""
ASOS Rounding Exploit Signal.

Theory: ASOS stations report temperatures rounded to the nearest whole °F.
This creates a systematic bias near settlement boundaries. For example, if
the true temperature distribution is centered at 74.6°F with a standard
deviation of 1°F, ASOS rounding means P(reported >= 75) is lower than the
continuous-distribution P(true >= 75) because values in [74.5, 75.0) round
down to 74.

This signal exploits the rounding by comparing the calibrated forecast mean's
proximity to the settlement boundary. When the mean is just below a boundary,
the market (which may price off continuous distributions) overestimates P(above).
When the mean is just above, the market underestimates P(above).
"""

from __future__ import annotations

import math

from loguru import logger

from src.alpha.registry import AlphaRegistry, AlphaSignal, SignalInputs


MAX_EDGE = 0.08
# Rounding matters most when the mean is within ±0.5°F of the boundary
ROUNDING_ZONE_F = 0.5


def _compute_asos_rounding(inputs: SignalInputs) -> float:
    """Compute edge from ASOS integer rounding near settlement boundaries."""
    forecast = inputs.calibrated_forecast
    if forecast is None:
        return 0.0

    forecast_mean = getattr(forecast, "mean", None) or getattr(
        forecast, "mean_f", None
    )
    if forecast_mean is None:
        return 0.0
    forecast_mean = float(forecast_mean)

    # Try to extract settlement threshold from the ticker
    # Tickers look like: KXHIGH-26APR16-T75 or KXLOW-26APR16-B72.5
    ticker = inputs.market_ticker
    threshold = _extract_threshold(ticker)
    if threshold is None:
        return 0.0

    # How far is the forecast mean from the threshold?
    # Fractional part of the mean tells us about rounding bias
    distance_to_threshold = forecast_mean - threshold
    fractional = forecast_mean - math.floor(forecast_mean)

    # Rounding bias: if the fractional part is in [0.0, 0.5), ASOS rounds down.
    # If in [0.5, 1.0), ASOS rounds up.
    # Near a boundary, this shifts the effective probability.

    # Edge exists when the mean is within the rounding zone of the threshold
    if abs(distance_to_threshold) > 2.0:
        return 0.0  # Too far from boundary for rounding to matter

    # Sigma for scaling
    sigma = 3.0
    if hasattr(forecast, "std") and forecast.std and forecast.std > 0:
        sigma = float(forecast.std)
    elif hasattr(forecast, "sigma") and forecast.sigma and forecast.sigma > 0:
        sigma = float(forecast.sigma)

    # The rounding bias is proportional to how close the mean is to .5
    # and inversely proportional to sigma (tighter distributions = more impact)
    rounding_sensitivity = 1.0 / max(sigma, 0.5)

    # When mean is just below threshold (e.g., 74.6 vs threshold 75):
    # ASOS rounding makes it harder to reach 75 → market overestimates P(>=75)
    # → NO has edge (negative signal)
    #
    # When mean is just above threshold (e.g., 75.4 vs threshold 75):
    # ASOS rounding makes it easier to report 75 → market underestimates P(>=75)
    # → YES has edge (positive signal)

    # Fractional distance from threshold
    frac_dist = distance_to_threshold - round(distance_to_threshold)

    if abs(frac_dist) < 0.05:
        return 0.0  # Dead center, no rounding bias

    edge = frac_dist * rounding_sensitivity * 0.03
    edge = max(-MAX_EDGE, min(MAX_EDGE, edge))

    return edge


def _extract_threshold(ticker: str) -> float | None:
    """Extract settlement threshold from a Kalshi ticker.

    Examples:
        KXHIGH-26APR16-T75 → 75.0
        KXLOW-26APR16-B72.5 → 72.5
    """
    if not ticker:
        return None
    parts = ticker.split("-")
    for part in parts:
        if part.startswith("T") or part.startswith("B"):
            try:
                return float(part[1:])
            except (ValueError, IndexError):
                continue
    return None


# Register signal
_signal = AlphaSignal(
    signal_id="asos_rounding",
    family="OBSERVATION",
    description="ASOS integer rounding exploit — bias near settlement boundaries",
    compute=_compute_asos_rounding,
    weight=0.65,
    is_active=True,
)

_registry = AlphaRegistry()
_registry.register(_signal)

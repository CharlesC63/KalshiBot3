"""
Opening Odds Anchor Signal — track opening price vs current for momentum.

Theory: The opening price of a Kalshi market reflects the "anchor" expectation
before new model data or observations arrive. As the day progresses, the market
should move to reflect new information. If the market has moved significantly
from its opening price, there is momentum (the new information is being priced
in gradually). If it HASN'T moved despite new information (detected via forecast
shift), the market is stale.

This signal measures the momentum: how far has the market moved from its
opening odds, and is the direction consistent with forecast changes?
"""

from __future__ import annotations

from loguru import logger

from src.alpha.registry import AlphaRegistry, AlphaSignal, SignalInputs


MAX_EDGE = 0.08
MIN_MOVE_CENTS = 3  # Minimum market move to consider meaningful

# Cache opening prices per ticker (first price we see for each market)
_opening_prices: dict[str, float] = {}


def _compute_opening_odds(inputs: SignalInputs) -> float:
    """Compute edge from market momentum relative to opening price."""
    ticker = inputs.market_ticker
    if not ticker:
        return 0.0

    current_price = inputs.market_price_yes
    if current_price <= 0 or current_price >= 1:
        return 0.0

    # Record opening price (first observation)
    if ticker not in _opening_prices:
        _opening_prices[ticker] = current_price
        return 0.0  # First observation — no momentum yet

    opening_price = _opening_prices[ticker]
    price_move = current_price - opening_price  # positive = market moved up
    abs_move_cents = abs(price_move) * 100

    if abs_move_cents < MIN_MOVE_CENTS:
        return 0.0  # Insufficient movement

    # Check if the forecast agrees with the direction of market movement
    forecast = inputs.calibrated_forecast
    if forecast is None:
        # No forecast to compare — pure momentum signal
        # Markets that have moved significantly tend to continue (momentum)
        edge = min(0.015 * (abs_move_cents / 5.0), MAX_EDGE)
        return edge if price_move > 0 else -edge

    forecast_mean = getattr(forecast, "mean", None) or getattr(
        forecast, "mean_f", None
    )
    if forecast_mean is None:
        edge = min(0.015 * (abs_move_cents / 5.0), MAX_EDGE)
        return edge if price_move > 0 else -edge

    # Compare forecast vs market implied probability
    # If market moved up AND forecast supports higher probability → momentum confirmed
    # If market moved up BUT forecast disagrees → potential mean reversion
    forecast_edge = float(forecast_mean) - 75.0  # Rough proxy: warmer than "neutral"

    # Check agreement: price moved up + forecast warm, or price moved down + forecast cool
    agrees = (price_move > 0 and forecast_edge > 0) or (
        price_move < 0 and forecast_edge < 0
    )

    if agrees:
        # Momentum confirmed by forecast — lean into the move
        edge = min(0.02 + 0.01 * (abs_move_cents / 5.0), MAX_EDGE)
    else:
        # Market moved against forecast — potential mean reversion
        # Fade the market move (bet against the movement)
        edge = min(0.01 + 0.005 * (abs_move_cents / 5.0), MAX_EDGE * 0.5)
        price_move = -price_move  # Reverse direction for mean reversion

    return edge if price_move > 0 else -edge


# Register signal
_signal = AlphaSignal(
    signal_id="opening_odds",
    family="MICROSTRUCTURE",
    description="Opening odds anchor — momentum from market price drift since open",
    compute=_compute_opening_odds,
    weight=0.55,
    is_active=True,
)

_registry = AlphaRegistry()
_registry.register(_signal)

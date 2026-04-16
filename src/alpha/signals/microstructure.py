"""
Stale Market Detector Signal.

Theory: Retail market makers on Kalshi frequently fail to update quotes when
new model runs arrive. A market whose bid-ask spread is wide (>8c) while the
EMOS forecast has shifted >0.8°F since last refresh is offering free edge.
"""

from __future__ import annotations

from loguru import logger

from src.alpha.registry import AlphaRegistry, AlphaSignal, SignalInputs


STALE_SPREAD_CENTS = 8
MIN_FORECAST_SHIFT_F = 0.8
MAX_EDGE = 0.12

# We track prior forecast means per station to detect shifts.
# Only updated when the forecast actually changes (new timestamp).
_prior_forecast_means: dict[str, float] = {}
_forecast_timestamps: dict[str, object] = {}  # station -> last forecast timestamp


def _compute_stale_market(inputs: SignalInputs) -> float:
    """Detect stale market pricing when forecast has shifted but market hasn't."""
    ob = inputs.orderbook
    if ob is None:
        return 0.0

    forecast = inputs.calibrated_forecast
    if forecast is None:
        return 0.0

    # Check bid-ask spread
    best_bid = getattr(ob, "best_bid", None)
    best_ask = getattr(ob, "best_ask", None)

    if best_bid is None or best_ask is None:
        # Try computing from mid_price
        mid = getattr(ob, "mid_price", None)
        if mid is None:
            return 0.0
        # No spread info available — can't detect staleness
        return 0.0

    spread_cents = best_ask - best_bid
    if spread_cents < STALE_SPREAD_CENTS:
        return 0.0  # Market is active, not stale

    # Check forecast shift
    forecast_mean = getattr(forecast, "mean", None) or getattr(
        forecast, "mean_f", None
    )
    if forecast_mean is None:
        return 0.0
    forecast_mean = float(forecast_mean)

    station = inputs.station

    # Only update cache when the forecast has genuinely changed (new timestamp)
    current_ts = getattr(inputs, "forecast_timestamp", None)
    prior_ts = _forecast_timestamps.get(station)
    prior_mean = _prior_forecast_means.get(station)

    if current_ts is not None and current_ts != prior_ts:
        # Forecast has been refreshed — update the cache
        _prior_forecast_means[station] = forecast_mean
        _forecast_timestamps[station] = current_ts
    elif current_ts is None and prior_mean is None:
        # First call, no timestamp tracking — seed the cache
        _prior_forecast_means[station] = forecast_mean

    if prior_mean is None:
        return 0.0  # First observation — no shift to measure

    forecast_shift = abs(forecast_mean - prior_mean)
    if forecast_shift < MIN_FORECAST_SHIFT_F:
        return 0.0

    # EMOS sigma for normalization
    sigma = 3.0
    if hasattr(forecast, "std") and forecast.std and forecast.std > 0:
        sigma = float(forecast.std)

    shift_z = forecast_shift / sigma
    edge = min(0.02 + 0.04 * shift_z, MAX_EDGE)

    # Direction: bet toward where the new forecast puts the probability
    if forecast_mean > prior_mean:
        return edge  # positive = YES (warmer)
    else:
        return -edge  # negative = NO (cooler)


# Register signal
_signal = AlphaSignal(
    signal_id="stale_market_detector",
    family="MICROSTRUCTURE",
    description="Stale market — wide spread + forecast shift = mispriced market",
    compute=_compute_stale_market,
    weight=0.70,
    is_active=True,
)

_registry = AlphaRegistry()
_registry.register(_signal)

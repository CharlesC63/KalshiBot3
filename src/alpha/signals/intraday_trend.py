"""
Intraday Trend Persistence Signal — temperature trend from last 3-6 hours.

Theory: Surface temperature trends over the last 3-6 hours contain strong
predictive information for the daily high/low. If the temperature has been
rising steadily for 4+ hours, the daily high is likely to exceed the current
observation. If it has been falling, the overnight low may be lower than
expected.

This differs from the metar_momentum signal in that it considers a longer
observation window (3-6 hours vs 3 observations) and specifically targets
the trend persistence rather than the gap from forecast.
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from src.alpha.registry import AlphaRegistry, AlphaSignal, SignalInputs


MIN_OBS = 4  # Need at least 4 observations for a trend
MAX_EDGE = 0.08
MIN_TREND_F = 1.5  # Minimum total trend magnitude in °F


def _compute_intraday_trend(inputs: SignalInputs) -> float:
    """Compute edge from intraday temperature trend persistence."""
    obs_list = inputs.metar_obs
    if not obs_list or len(obs_list) < MIN_OBS:
        return 0.0

    forecast = inputs.calibrated_forecast
    if forecast is None:
        return 0.0

    # Extract temperatures from the last 6 observations (newest first)
    temps = []
    for obs in obs_list[:6]:
        t = None
        if isinstance(obs, dict):
            t = obs.get("temp_f") or obs.get("temperature_f") or obs.get("tmpf")
        elif hasattr(obs, "temp_f"):
            t = obs.temp_f
        elif hasattr(obs, "temperature_f"):
            t = obs.temperature_f
        if t is not None:
            try:
                temps.append(float(t))
            except (TypeError, ValueError):
                continue

    if len(temps) < MIN_OBS:
        return 0.0

    # Total trend: newest - oldest (positive = warming)
    total_trend = temps[0] - temps[-1]

    if abs(total_trend) < MIN_TREND_F:
        return 0.0

    # Check trend consistency: use simple linear regression slope sign
    # If R² is high, the trend is persistent (not noisy)
    x = np.arange(len(temps), dtype=np.float64)
    y = np.array(temps[::-1], dtype=np.float64)  # Reverse: oldest first for regression
    if len(x) < 2:
        return 0.0

    # Simple correlation for trend consistency
    correlation = np.corrcoef(x, y)[0, 1]
    if np.isnan(correlation):
        return 0.0

    r_squared = correlation ** 2
    if r_squared < 0.5:
        return 0.0  # Trend is noisy, not persistent

    # EMOS sigma for normalization
    sigma = 3.0
    if hasattr(forecast, "std") and forecast.std and forecast.std > 0:
        sigma = float(forecast.std)

    trend_z = abs(total_trend) / sigma

    # Edge scales with trend magnitude and persistence
    edge = min(0.02 + 0.02 * trend_z * r_squared, MAX_EDGE)

    # Direction: positive trend (warming) = YES has edge for HIGH markets
    if total_trend < 0:
        edge = -edge

    return edge


# Register signal
_signal = AlphaSignal(
    signal_id="intraday_trend",
    family="OBSERVATION",
    description="Intraday trend persistence — 3-6 hour temperature trend for daily extremes",
    compute=_compute_intraday_trend,
    weight=0.70,
    is_active=True,
)

_registry = AlphaRegistry()
_registry.register(_signal)

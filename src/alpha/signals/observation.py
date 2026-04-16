"""
METAR Momentum Signal.

Theory: Real-time surface observations at the settlement airport reveal
information NWP models cannot yet see (boundary layer evolution, sea breeze
timing, urban heat island). When the last N observations are consistently
trending away from the EMOS forecast, the market is mispriced.
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from src.alpha.registry import AlphaRegistry, AlphaSignal, SignalInputs


MIN_OBS = 3
MIN_TREND_F = 1.0
MAX_EDGE = 0.10


def _compute_metar_momentum(inputs: SignalInputs) -> float:
    """Compute edge from METAR observation momentum vs forecast."""
    obs_list = inputs.metar_obs
    if not obs_list or len(obs_list) < MIN_OBS:
        return 0.0

    forecast = inputs.calibrated_forecast
    if forecast is None:
        return 0.0

    forecast_mean = getattr(forecast, "mean", None) or getattr(
        forecast, "mean_f", None
    )
    if forecast_mean is None:
        return 0.0

    # Extract temperature from the last MIN_OBS METAR observations (newest first)
    temps = []
    for obs in obs_list[:MIN_OBS]:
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

    latest_temp = temps[0]
    oldest_temp = temps[-1]
    trend = latest_temp - oldest_temp  # positive = warming

    # Check all deltas point the same direction (consistent trend)
    deltas = [temps[i] - temps[i + 1] for i in range(len(temps) - 1)]
    all_positive = all(d > 0 for d in deltas)
    all_negative = all(d < 0 for d in deltas)
    if not (all_positive or all_negative):
        return 0.0

    # Gap between latest observation and EMOS forecast
    obs_forecast_gap = latest_temp - float(forecast_mean)

    if abs(obs_forecast_gap) < MIN_TREND_F:
        return 0.0

    # EMOS sigma for normalization
    sigma = 3.0
    if hasattr(forecast, "std") and forecast.std and forecast.std > 0:
        sigma = float(forecast.std)
    elif hasattr(forecast, "sigma") and forecast.sigma and forecast.sigma > 0:
        sigma = float(forecast.sigma)

    gap_z = abs(obs_forecast_gap) / sigma

    # Trend consistent with gap amplifies signal
    trend_consistent = (obs_forecast_gap > 0 and trend > 0) or (
        obs_forecast_gap < 0 and trend < 0
    )

    base_edge = 0.03 + 0.025 * gap_z
    if trend_consistent:
        base_edge *= 1.4

    edge = min(base_edge, MAX_EDGE)

    # Direction: positive edge = YES (warmer than forecast)
    if obs_forecast_gap < 0:
        edge = -edge

    return edge


# Register signal
_signal = AlphaSignal(
    signal_id="metar_momentum",
    family="OBSERVATION",
    description="METAR observation momentum — real-time obs trending away from forecast",
    compute=_compute_metar_momentum,
    weight=0.85,
    is_active=True,
)

_registry = AlphaRegistry()
_registry.register(_signal)

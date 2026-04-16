"""
NWS API Client — National Weather Service forecast and CLI report fetching.

WHY NWS DATA?
    The NWS forecast is what Kalshi market prices implicitly track. Most
    participants price off the NWS point forecast, which means:
    1. When our calibrated model disagrees with NWS, that's tradeable edge.
    2. When NWS has a known bias (e.g., warm winter mins), we can exploit it.
    3. The NWS CLI report is the ACTUAL settlement data product.

KEY INSIGHT — NWS WARM BIAS:
    The NWS has a documented warm bias in winter minimum temperature forecasts,
    particularly during cold high-pressure events (clear skies, light winds).
    The bias can be 2-6°F because NWS models underestimate radiative cooling.
    This creates systematic edge in winter low-temperature markets.

API ENDPOINTS:
    - api.weather.gov/gridpoints/{office}/{gridX},{gridY}/forecast
    - api.weather.gov/gridpoints/{office}/{gridX},{gridY}/forecast/hourly
    - api.weather.gov/products/types/CLI/locations/{station}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional
import re

import httpx
import pandas as pd
from loguru import logger


@dataclass
class NWSPeriod:
    """A single NWS forecast period (e.g., 'Tonight', 'Tuesday')."""

    name: str
    temp_f: int
    is_daytime: bool
    start_time: datetime
    end_time: datetime
    short_forecast: str
    wind_speed: str = ""
    wind_direction: str = ""


@dataclass
class NWSForecast:
    """Complete NWS grid-point forecast."""

    issue_time: datetime
    periods: list[NWSPeriod]


@dataclass
class CLIReport:
    """Parsed NWS CLI (Climatological Local Information) report.

    This is the ACTUAL data product that Kalshi uses for settlement.
    The CLI is issued daily and contains the official max/min temperature
    recorded at the ASOS station.
    """

    station: str
    report_date: date
    max_temp_f: float | None = None
    min_temp_f: float | None = None
    avg_temp_f: float | None = None
    precip_inches: float | None = None
    raw_text: str = ""
    parsed_successfully: bool = False


# --- NWS Warm Bias Correction Table ---
#
# These values represent the historical bias (forecast - observed) in °F.
# Negative = NWS forecasts too warm (over-forecasts temperature).
# Positive = NWS forecasts too cold (under-forecasts temperature).
#
# The table is organized by (target, month) where:
# - target "max" = daily maximum temperature
# - target "min" = daily minimum temperature
#
# KNOWN PATTERNS:
# - Winter minimum forecasts: NWS is biased warm by 2-6°F
#   Cause: models underestimate radiative cooling during cold high-pressure
#   events (clear skies, light winds, dry air). The actual low temperature
#   can be dramatically colder than forecast.
# - Summer maximum forecasts: NWS is generally within ±1°F
#   The boundary layer mixing process that drives daytime highs is well-modeled.
# - Transition seasons: variable, station-dependent
#
# This table provides DEFAULT corrections. The EMOS calibrator's 'a' parameter
# learns station-specific biases that override these defaults over time.

NWS_BIAS_TABLE: dict[str, dict[int, float]] = {
    # (target, month) -> bias in °F (negative = NWS forecasts too warm)
    "max": {
        1: -0.5,
        2: -0.5,
        3: -0.3,
        4: 0.0,
        5: 0.2,
        6: 0.3,
        7: 0.5,
        8: 0.3,
        9: 0.0,
        10: -0.2,
        11: -0.3,
        12: -0.5,
    },
    "min": {
        # Winter months show the largest warm bias
        1: -3.0,  # January: strong radiative cooling bias
        2: -2.5,
        3: -1.5,
        4: -0.5,
        5: 0.0,
        6: 0.0,
        7: 0.0,
        8: 0.0,
        9: -0.3,
        10: -1.0,
        11: -2.0,
        12: -3.0,  # December: strong radiative cooling bias
    },
}


def fetch_nws_forecast(
    office: str,
    grid_x: int,
    grid_y: int,
) -> NWSForecast:
    """Fetch the NWS grid-point forecast.

    This is the human-readable forecast that most Kalshi traders price off of.
    When our calibrated model disagrees with this forecast, that's edge.

    Args:
        office: NWS Weather Forecast Office ID (e.g., "OKX" for New York).
        grid_x: Grid X coordinate for the forecast point.
        grid_y: Grid Y coordinate for the forecast point.

    Returns:
        NWSForecast with period-by-period temperature forecasts.
    """
    url = f"https://api.weather.gov/gridpoints/{office}/{grid_x},{grid_y}/forecast"

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(
                url,
                headers={
                    "User-Agent": "KalshiBot/3.0 (weather trading research)",
                    "Accept": "application/geo+json",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        properties = data.get("properties", {})
        update_time = properties.get("updateTime", "")
        issue_time = datetime.fromisoformat(update_time.replace("Z", "+00:00"))

        periods = []
        for p in properties.get("periods", []):
            periods.append(
                NWSPeriod(
                    name=p["name"],
                    temp_f=p["temperature"],
                    is_daytime=p["isDaytime"],
                    start_time=datetime.fromisoformat(
                        p["startTime"].replace("Z", "+00:00")
                    ),
                    end_time=datetime.fromisoformat(
                        p["endTime"].replace("Z", "+00:00")
                    ),
                    short_forecast=p.get("shortForecast", ""),
                    wind_speed=p.get("windSpeed", ""),
                    wind_direction=p.get("windDirection", ""),
                )
            )

        logger.debug(f"Fetched NWS forecast for {office}/{grid_x},{grid_y}: {len(periods)} periods")
        return NWSForecast(issue_time=issue_time, periods=periods)

    except httpx.HTTPError as e:
        logger.error(f"NWS forecast API error for {office}/{grid_x},{grid_y}: {e}")
        raise


def fetch_nws_hourly(
    office: str,
    grid_x: int,
    grid_y: int,
) -> pd.DataFrame:
    """Fetch hourly NWS forecast data.

    Returns a DataFrame with hourly temperature forecasts, useful for
    intraday temperature curve analysis.

    Returns:
        DataFrame with columns [valid_time, temp_f, wind_speed, short_forecast].
    """
    url = f"https://api.weather.gov/gridpoints/{office}/{grid_x},{grid_y}/forecast/hourly"

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(
                url,
                headers={
                    "User-Agent": "KalshiBot/3.0 (weather trading research)",
                    "Accept": "application/geo+json",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        rows = []
        for p in data.get("properties", {}).get("periods", []):
            rows.append(
                {
                    "valid_time": datetime.fromisoformat(
                        p["startTime"].replace("Z", "+00:00")
                    ),
                    "temp_f": p["temperature"],
                    "wind_speed": p.get("windSpeed", ""),
                    "short_forecast": p.get("shortForecast", ""),
                }
            )

        df = pd.DataFrame(rows)
        logger.debug(f"Fetched NWS hourly for {office}/{grid_x},{grid_y}: {len(df)} hours")
        return df

    except httpx.HTTPError as e:
        logger.error(f"NWS hourly API error for {office}/{grid_x},{grid_y}: {e}")
        return pd.DataFrame(columns=["valid_time", "temp_f", "wind_speed", "short_forecast"])


def fetch_nws_cli_report(
    station_icao: str,
    target_date: date,
) -> CLIReport | None:
    """Fetch the official NWS CLI (Climatological Local Information) report.

    This is the ACTUAL settlement data for Kalshi temperature markets.
    The CLI is a text product that reports the official max/min temperature
    recorded at the ASOS station for the given date.

    Available from: api.weather.gov/products/types/CLI/locations/{station}

    Args:
        station_icao: ICAO station code (e.g., "KNYC").
        target_date: The date to fetch the CLI for.

    Returns:
        CLIReport with parsed max/min temperatures, or None if not available.
    """
    # Strip K prefix for 3-letter station ID used in CLI
    station_3letter = station_icao[1:] if station_icao.startswith("K") else station_icao

    url = f"https://api.weather.gov/products/types/CLI/locations/{station_3letter}"

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(
                url,
                headers={
                    "User-Agent": "KalshiBot/3.0 (weather trading research)",
                    "Accept": "application/json",
                },
            )
            resp.raise_for_status()
            products = resp.json()

        # Find the product matching our target date
        for product_ref in products.get("@graph", []):
            product_url = product_ref.get("@id", "")
            if not product_url:
                continue

            # Fetch the actual product text
            with httpx.Client(timeout=30.0) as client:
                prod_resp = client.get(
                    product_url,
                    headers={
                        "User-Agent": "KalshiBot/3.0 (weather trading research)",
                        "Accept": "application/json",
                    },
                )
                prod_resp.raise_for_status()
                prod_data = prod_resp.json()

            product_text = prod_data.get("productText", "")
            if not product_text:
                continue

            # Check if this CLI is for our target date
            cli = _parse_cli_text(station_icao, product_text)
            if cli and cli.report_date == target_date:
                return cli

        logger.info(f"No CLI report found for {station_icao} on {target_date}")
        return None

    except httpx.HTTPError as e:
        logger.error(f"NWS CLI API error for {station_icao}: {e}")
        return None


def _parse_cli_text(station_icao: str, text: str) -> CLIReport | None:
    """Parse a NWS CLI text product into structured data.

    The CLI format is semi-structured text. Key fields:
    - MAXIMUM TEMPERATURE (°F)
    - MINIMUM TEMPERATURE (°F)
    - AVERAGE TEMPERATURE (°F)
    - PRECIPITATION (INCHES)

    Example excerpt:
        WEATHER ITEM   OBSERVED   ...
        MAXIMUM TEMPERATURE (F)      85    ...
        MINIMUM TEMPERATURE (F)      62    ...
    """
    report = CLIReport(station=station_icao, report_date=date.today(), raw_text=text)

    # Extract date from the CLI header
    date_match = re.search(r"CLIMATE REPORT FOR\s+.*?(\d{2}/\d{2}/\d{4})", text, re.IGNORECASE)
    if date_match:
        try:
            report.report_date = datetime.strptime(date_match.group(1), "%m/%d/%Y").date()
        except ValueError:
            pass

    # Extract max temperature
    max_match = re.search(
        r"MAXIMUM\s+TEMPERATURE\s*\(F\)\s+(-?\d+)", text, re.IGNORECASE
    )
    if max_match:
        report.max_temp_f = float(max_match.group(1))

    # Extract min temperature
    min_match = re.search(
        r"MINIMUM\s+TEMPERATURE\s*\(F\)\s+(-?\d+)", text, re.IGNORECASE
    )
    if min_match:
        report.min_temp_f = float(min_match.group(1))

    # Extract average temperature
    avg_match = re.search(
        r"AVERAGE\s+TEMPERATURE\s*\(F\)\s+(-?\d+\.?\d*)", text, re.IGNORECASE
    )
    if avg_match:
        report.avg_temp_f = float(avg_match.group(1))

    # Extract precipitation
    precip_match = re.search(
        r"PRECIPITATION\s*\(INCHES\)\s+([\d.]+|T|0\.00)", text, re.IGNORECASE
    )
    if precip_match:
        val = precip_match.group(1)
        report.precip_inches = 0.001 if val == "T" else float(val)

    report.parsed_successfully = report.max_temp_f is not None or report.min_temp_f is not None
    return report


def detect_nws_warm_bias(
    nws_forecast_temp_f: float,
    target: str,
    month: int,
    station_icao: str | None = None,
) -> float:
    """Detect and quantify the known NWS warm bias for a forecast.

    The NWS has documented systematic biases, particularly:
    - Winter min temps biased warm by 2-6°F during cold high-pressure events
      (underestimates radiative cooling in clear, calm, dry conditions)
    - Summer max temps generally within ±1°F

    Args:
        nws_forecast_temp_f: The NWS forecasted temperature in °F.
        target: "max" or "min" forecast type.
        month: Month number (1-12).
        station_icao: Optional station for station-specific corrections.

    Returns:
        Estimated bias in °F (negative = NWS forecasts too warm).
    """
    base_bias = NWS_BIAS_TABLE.get(target, {}).get(month, 0.0)

    # Station-specific adjustments could be loaded from a trained model,
    # but the EMOS calibrator's 'a' parameter handles this more rigorously.
    # This table provides a reasonable prior for before EMOS is trained.

    return base_bias


def get_seasonal_correction(
    target: str,
    month: int,
) -> float:
    """Get the seasonal bias correction for NWS forecasts.

    This is a simple lookup table that provides default corrections.
    The EMOS calibrator learns more accurate corrections over time,
    but this table is useful for cold-start situations.

    Args:
        target: "max" or "min".
        month: Month number (1-12).

    Returns:
        Correction in °F to add to NWS forecast to debias it.
        (If NWS is warm-biased, correction is negative.)
    """
    return NWS_BIAS_TABLE.get(target, {}).get(month, 0.0)

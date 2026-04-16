"""
METAR Observation Poller — Real-time surface weather observations.

WHY METAR?
    Settlement on Kalshi temperature markets is determined by the NWS CLI
    (Climatological Local Information) report, which is compiled from ASOS
    METAR observations at official airport stations. The bot needs the same
    data the settlement system uses, not commercial weather station data.

METAR (Meteorological Terminal Aviation Routine Weather Report) is the
international standard for reporting surface weather observations. ASOS
(Automated Surface Observing System) stations at airports generate these
reports every hour (METAR) and on significant changes (SPECI).

DATA SOURCES:
    Primary: Aviation Weather Center API (aviationweather.gov/api/data/metar)
        - Real-time, ~5 minute latency
        - Official FAA/NWS data source
    Backup: Iowa Environmental Mesonet (mesonet.agron.iastate.edu)
        - Historical archive going back decades
        - Slightly higher latency but more reliable for backfill

DST WINDOW EXPLOIT (detailed in comments below):
    The NWS CLI uses LOCAL STANDARD TIME for day boundaries. When DST is active,
    the observation window extends by 1 hour. Many traders miss this and
    incorrectly attribute late-night temperatures to the following day.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class MetarObs:
    """A single METAR observation parsed into structured fields.

    Attributes:
        station: ICAO station code (e.g., "KJFK").
        obs_time_utc: Observation time in UTC.
        temp_f: Temperature in Fahrenheit.
        dewpoint_f: Dewpoint temperature in Fahrenheit.
        raw_metar: The raw METAR text string.
        is_speci: True if this is a SPECI (special) observation.
        wind_speed_kt: Wind speed in knots.
        wind_dir_deg: Wind direction in degrees.
        visibility_sm: Visibility in statute miles.
    """

    station: str
    obs_time_utc: datetime
    temp_f: float
    dewpoint_f: float
    raw_metar: str
    is_speci: bool = False
    wind_speed_kt: float | None = None
    wind_dir_deg: int | None = None
    visibility_sm: float | None = None


def _celsius_to_fahrenheit(c: float) -> float:
    return c * 9.0 / 5.0 + 32.0


def _parse_metar_temp(temp_str: str) -> float | None:
    """Parse METAR temperature string (e.g., 'M02' for -2°C, '15' for 15°C).

    METAR reports temperature in whole degrees Celsius.
    'M' prefix indicates negative temperatures.
    """
    if not temp_str:
        return None
    try:
        if temp_str.startswith("M"):
            return -float(temp_str[1:])
        return float(temp_str)
    except (ValueError, IndexError):
        return None


def fetch_recent_metars(
    station_icao: str,
    hours_back: int = 6,
) -> list[MetarObs]:
    """Fetch recent METAR observations for a station.

    Uses the Aviation Weather Center API as primary source, with Iowa Mesonet
    as fallback if the primary fails.

    Args:
        station_icao: ICAO station code (e.g., "KJFK").
        hours_back: Number of hours of history to fetch (default: 6).

    Returns:
        List of MetarObs sorted by observation time (newest first).
    """
    # Try primary source first
    observations = _fetch_from_awc(station_icao, hours_back)

    if not observations:
        logger.warning(
            f"AWC API returned no data for {station_icao}, trying Iowa Mesonet backup"
        )
        observations = _fetch_from_iowa_mesonet(station_icao, hours_back)

    observations.sort(key=lambda x: x.obs_time_utc, reverse=True)
    logger.debug(f"Fetched {len(observations)} METARs for {station_icao}")
    return observations


def _fetch_from_awc(station_icao: str, hours_back: int) -> list[MetarObs]:
    """Fetch METARs from Aviation Weather Center API (primary source).

    API endpoint: https://aviationweather.gov/api/data/metar
    Returns CSV data with decoded METAR fields.
    """
    url = "https://aviationweather.gov/api/data/metar"
    params = {
        "ids": station_icao,
        "format": "json",
        "hours": hours_back,
        "taf": "false",
    }

    observations = []
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

        for entry in data:
            try:
                temp_c = entry.get("temp")
                dewp_c = entry.get("dewp")
                if temp_c is None:
                    continue

                raw_time = entry["obsTime"]
                if isinstance(raw_time, (int, float)):
                    obs_time = datetime.fromtimestamp(
                        raw_time, tz=timezone.utc
                    )
                else:
                    obs_time = datetime.fromisoformat(
                        str(raw_time).replace("Z", "+00:00")
                    )

                observations.append(
                    MetarObs(
                        station=station_icao,
                        obs_time_utc=obs_time,
                        temp_f=_celsius_to_fahrenheit(float(temp_c)),
                        dewpoint_f=_celsius_to_fahrenheit(float(dewp_c))
                        if dewp_c is not None
                        else np.nan,
                        raw_metar=entry.get("rawOb", ""),
                        is_speci="SPECI" in entry.get("rawOb", ""),
                        wind_speed_kt=entry.get("wspd"),
                        wind_dir_deg=entry.get("wdir"),
                        visibility_sm=entry.get("visib"),
                    )
                )
            except (KeyError, ValueError, TypeError, AttributeError) as e:
                logger.debug(f"Skipping malformed METAR entry: {e}")
                continue

    except httpx.HTTPError as e:
        logger.warning(f"AWC API error for {station_icao}: {e}")

    return observations


def _fetch_from_iowa_mesonet(station_icao: str, hours_back: int) -> list[MetarObs]:
    """Fetch METARs from Iowa Environmental Mesonet (backup source).

    API endpoint: https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py
    Excellent historical archive, slightly higher latency than AWC.
    """
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=hours_back)

    url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    params = {
        "station": station_icao[1:] if station_icao.startswith("K") else station_icao,
        "data": "all",
        "year1": start.year,
        "month1": start.month,
        "day1": start.day,
        "hour1": start.hour,
        "year2": now.year,
        "month2": now.month,
        "day2": now.day,
        "hour2": now.hour,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "elev": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
        "report_type": "3",  # METAR + SPECI
    }

    observations = []
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()

        lines = resp.text.strip().split("\n")
        if len(lines) < 2:
            return observations

        header = lines[0].split(",")
        for line in lines[1:]:
            fields = line.split(",")
            if len(fields) < len(header):
                continue

            row = dict(zip(header, fields))
            try:
                tmpf = row.get("tmpf", "M")
                dwpf = row.get("dwpf", "M")
                if tmpf == "M":
                    continue

                obs_time = datetime.strptime(
                    row["valid"], "%Y-%m-%d %H:%M"
                ).replace(tzinfo=timezone.utc)

                observations.append(
                    MetarObs(
                        station=station_icao,
                        obs_time_utc=obs_time,
                        temp_f=float(tmpf),
                        dewpoint_f=float(dwpf) if dwpf != "M" else np.nan,
                        raw_metar=row.get("metar", ""),
                        is_speci="SPECI" in row.get("metar", ""),
                    )
                )
            except (KeyError, ValueError) as e:
                logger.debug(f"Skipping malformed Iowa Mesonet row: {e}")
                continue

    except httpx.HTTPError as e:
        logger.warning(f"Iowa Mesonet API error for {station_icao}: {e}")

    return observations


def fetch_daily_max_min(
    station_icao: str,
    target_date: date,
) -> tuple[float, float]:
    """Fetch daily max and min temperatures from METAR observations.

    This is the ground truth that matches NWS CLI settlement methodology.
    The CLI compiles its max/min from the same ASOS observations we're reading.

    IMPORTANT: Uses LOCAL STANDARD TIME day boundaries, not UTC or local
    daylight time. See is_dst_active() for details.

    Args:
        station_icao: ICAO station code.
        target_date: The date to compute max/min for.

    Returns:
        (max_temp_f, min_temp_f) tuple in Fahrenheit.

    Raises:
        ValueError: If no observations available for the date.
    """
    # Fetch 36 hours of METARs to ensure full day coverage
    observations = fetch_recent_metars(station_icao, hours_back=36)

    if not observations:
        raise ValueError(f"No METAR observations available for {station_icao}")

    # Filter to the target date's observation window (local standard time)
    # We need the station's timezone to determine LST boundaries
    valid_obs = []
    for obs in observations:
        obs_date_lst = _get_lst_date(obs.obs_time_utc, station_icao)
        if obs_date_lst == target_date:
            valid_obs.append(obs)

    if not valid_obs:
        raise ValueError(
            f"No METAR observations for {station_icao} on {target_date} (LST)"
        )

    temps = [obs.temp_f for obs in valid_obs]
    return max(temps), min(temps)


def fetch_omo_6hr_max(
    station_icao: str,
    utc_time: datetime,
) -> float | None:
    """Fetch the 6-hour observation max from METAR OMO (Observation Max Over) remarks.

    CRITICAL: The OMO remark in METAR reports the maximum temperature observed
    in the previous 6 hours. This often reveals the day's likely high temperature
    BEFORE hourly METARs capture it — a significant edge.

    The OMO is reported in the 6-hourly METAR observations (00Z, 06Z, 12Z, 18Z).

    Args:
        station_icao: ICAO station code.
        utc_time: Current UTC time (will look back to find the most recent 6hr METAR).

    Returns:
        Maximum temperature in °F from the OMO remark, or None if not available.
    """
    observations = fetch_recent_metars(station_icao, hours_back=8)

    for obs in observations:
        # Look for the 6-hourly max temperature remark in raw METAR
        # Format: 1SNTTTT where S=sign, N=tenths, TTTT=temp in tenths of °C
        raw = obs.raw_metar
        if not raw:
            continue

        # Check for the 1-group (6-hour max) in remarks
        # Pattern: 1[0|1]NNN where first digit after 1 is sign (0=pos, 1=neg)
        parts = raw.split()
        for part in parts:
            if len(part) == 5 and part[0] == "1" and part[1] in ("0", "1"):
                try:
                    sign = 1 if part[1] == "0" else -1
                    temp_tenths_c = int(part[2:]) * sign
                    temp_c = temp_tenths_c / 10.0
                    temp_f = _celsius_to_fahrenheit(temp_c)
                    logger.debug(
                        f"Found OMO 6hr max for {station_icao}: {temp_f:.1f}°F"
                    )
                    return temp_f
                except ValueError:
                    continue

    return None


def is_dst_active(station_icao: str, utc_time: datetime) -> bool:
    """Check if Daylight Saving Time is active at a station.

    DST WINDOW EXPLOIT — READ CAREFULLY:

    The NWS CLI (Climatological Local Information) report uses LOCAL STANDARD
    TIME (LST) for its observation day boundaries, regardless of whether DST
    is in effect. This creates an exploitable edge:

    When DST is ACTIVE:
        - Midnight LST = 1:00 AM local daylight time (LDT)
        - The observation period is midnight LST to midnight LST
        - In clock time, this is 1:00 AM LDT to 1:00 AM LDT the next day
        - This means the observation window extends 1 hour past "midnight" on the clock

    The exploit:
        A temperature reading at 12:30 AM local daylight time is actually 11:30 PM
        local standard time — it counts toward the CURRENT day, not the next day.
        Many traders incorrectly attribute these late-night temperatures to the
        following day, especially during summer heat events where overnight lows
        may not occur until after midnight clock time.

    Example:
        July 15, DST is active. At 12:30 AM EDT (= 11:30 PM EST), the temperature
        is 88°F. Naive bots attribute this to July 16. But the CLI attributes it
        to July 15 because it's before midnight LST. If the market is pricing
        July 15's high based on readings through midnight EDT, they're missing
        this data point.

    Args:
        station_icao: ICAO station code.
        utc_time: The UTC time to check.

    Returns:
        True if DST is currently active at the station's location.
    """
    tz_map = _get_station_timezone(station_icao)
    if tz_map is None:
        return False

    local_time = utc_time.astimezone(ZoneInfo(tz_map))
    # DST offset is the difference between the current UTC offset and the standard offset
    return bool(local_time.dst())


def _get_lst_date(utc_time: datetime, station_icao: str) -> date:
    """Convert a UTC time to a local-standard-time date for CLI day boundaries.

    The NWS CLI always uses LST regardless of DST. This function converts
    a UTC timestamp to the correct LST date for observation attribution.
    """
    tz_name = _get_station_timezone(station_icao)
    if tz_name is None:
        # Fallback: assume Eastern
        tz_name = "America/New_York"

    tz = ZoneInfo(tz_name)

    # Get the standard UTC offset (non-DST) for this timezone
    # by checking a date in January (guaranteed non-DST for US timezones)
    jan_time = datetime(utc_time.year, 1, 15, tzinfo=timezone.utc)
    std_offset = jan_time.astimezone(tz).utcoffset()

    # Apply standard offset to get LST
    lst_time = utc_time + std_offset
    return lst_time.date()


def _get_station_timezone(station_icao: str) -> str | None:
    """Look up timezone for a station from the stations config.

    Returns IANA timezone string (e.g., "America/New_York") or None.
    """
    import yaml
    from pathlib import Path

    config_path = Path(__file__).resolve().parent.parent.parent / "config" / "stations.yaml"
    try:
        with open(config_path) as f:
            data = yaml.safe_load(f)
        station = data["stations"].get(station_icao)
        if station:
            return station.get("timezone")
    except Exception:
        pass

    # Fallback mapping for common prefixes
    fallback = {
        "K": "America/New_York",  # Default for US stations
    }
    if station_icao and station_icao[0] in fallback:
        return fallback[station_icao[0]]

    return None

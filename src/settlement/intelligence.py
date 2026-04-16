"""
Settlement Intelligence Engine — Sprint 5.

Bridges forecast probabilities to market settlement probabilities,
accounting for ASOS rounding, DST windows, and NWS bias.

KEY INSIGHT:
    Kalshi temperature markets settle on the NWS CLI (Climatological Local
    Information) report, NOT on the actual air temperature. The CLI report
    is compiled from ASOS METAR observations, which have specific rounding
    rules and time-attribution conventions. Understanding these rules
    creates computable, exploitable edges that pure forecast models miss.

THE SETTLEMENT PIPELINE:
    1. ASOS sensor reads temperature in Celsius (0.1C resolution)
    2. Rounded to nearest 0.1C
    3. Converted to Fahrenheit: F = C * 9/5 + 32
    4. Rounded to nearest integer F for the CLI report
    5. CLI report attributes observations to LOCAL STANDARD TIME day

    This F->C->F rounding creates an ambiguity zone of ~1-2F around each
    integer threshold. A model predicting 85.4F should NOT assign the same
    edge as one predicting 83.2F, even though both round to the same side.

DST WINDOW EXPLOIT:
    NWS CLI uses local standard time (LST) for day boundaries, regardless
    of whether DST is active. During DST:
    - Midnight LST = 1:00 AM local daylight time
    - The observation window effectively extends by 1 hour
    - Late-night temperatures near midnight can be attributed differently
      than naive traders expect
    - Fall-back is especially dangerous: the 1-2 AM hour is doubled,
      creating ambiguous attribution
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Optional

import numpy as np
from loguru import logger

try:
    import zoneinfo
    ZoneInfo = zoneinfo.ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo

from src.calibration.emos import CalibratedForecast
from src.ingestion.kalshi import KalshiMarket


# --- Enums & Data Classes ---


class ComparisonType(str, Enum):
    """How the market settles relative to the threshold."""
    ABOVE = "ABOVE"   # "Will the high EXCEED X?" -> settles YES if obs >= threshold
    BELOW = "BELOW"   # "Will the low be BELOW X?" -> settles YES if obs <= threshold
    RANGE = "RANGE"   # "Will the temp be BETWEEN X and Y?"


class SettlementSource(str, Enum):
    """Where Kalshi pulls the official settlement number."""
    NWS_CLI = "NWS_CLI"
    NWS_HOURLY = "NWS_HOURLY"


@dataclass
class MarketStructure:
    """Parsed structure of a Kalshi weather market.

    Extracted from the market title / ticker using regex patterns.

    Attributes:
        threshold_f: The temperature threshold in Fahrenheit.
        comparison: ABOVE, BELOW, or RANGE.
        settlement_source: Where the settlement value comes from.
        station_icao: The ICAO code for the weather station.
        target_date: The date the market settles on.
        market_type: "high_temp" or "low_temp".
        threshold_upper_f: Upper bound for RANGE markets (None otherwise).
    """
    threshold_f: float
    comparison: ComparisonType
    settlement_source: SettlementSource = SettlementSource.NWS_CLI
    station_icao: str = ""
    target_date: Optional[date] = None
    market_type: str = "high_temp"
    threshold_upper_f: Optional[float] = None


@dataclass
class SettlementProbability:
    """Result of the settlement intelligence computation.

    Attributes:
        p_yes: Final adjusted probability that the market settles YES.
        p_yes_raw: Probability before any settlement adjustments.
        rounding_adj: Change from ASOS rounding correction.
        dst_adj: Change from DST observation window correction.
        bias_adj: Change from NWS bias correction.
        is_high_uncertainty: True if DST transition or data quality issue.
        uncertainty_reasons: Human-readable flags for uncertainty sources.
        expected_settlement_f: Best estimate of the actual settlement value.
    """
    p_yes: float
    p_yes_raw: float
    rounding_adj: float = 0.0
    dst_adj: float = 0.0
    bias_adj: float = 0.0
    is_high_uncertainty: bool = False
    uncertainty_reasons: list[str] = field(default_factory=list)
    expected_settlement_f: float = 0.0


# --- City / Ticker Lookup Tables ---

# Maps city keywords found in market titles to ICAO station codes
CITY_TO_ICAO = {
    "nyc": "KNYC", "new york": "KNYC", "central park": "KNYC",
    "chicago": "KMDW", "midway": "KMDW", "mdw": "KMDW",
    "houston": "KHOU", "hobby": "KHOU", "hou": "KHOU",
    "phoenix": "KPHX", "phx": "KPHX",
    "dallas": "KDFW", "dfw": "KDFW",
    "denver": "KDEN", "den": "KDEN",
    "atlanta": "KATL", "atl": "KATL",
    "los angeles": "KLAX", "la": "KLAX", "lax": "KLAX",
    "san francisco": "KSFO", "sf": "KSFO", "sfo": "KSFO",
    "miami": "KMIA", "mia": "KMIA",
    "boston": "KBOS", "bos": "KBOS",
    "seattle": "KSEA", "sea": "KSEA",
    "washington": "KDCA", "dc": "KDCA", "dca": "KDCA",
    "minneapolis": "KMSP", "msp": "KMSP",
    "las vegas": "KLAS", "vegas": "KLAS", "las": "KLAS",
}

# Ticker prefix to ICAO mapping (from stations.yaml)
TICKER_PREFIX_TO_ICAO = {
    "HIGHNY": "KNYC", "LOWNY": "KNYC",
    "HIGHCHI": "KMDW", "LOWCHI": "KMDW",
    "HIGHHOU": "KHOU", "LOWHOU": "KHOU",
    "HIGHPHX": "KPHX", "LOWPHX": "KPHX",
    "HIGHDAL": "KDFW", "LOWDAL": "KDFW",
    "HIGHDEN": "KDEN", "LOWDEN": "KDEN",
    "HIGHATL": "KATL", "LOWATL": "KATL",
    "HIGHLAX": "KLAX", "LOWLAX": "KLAX",
    "HIGHSFO": "KSFO", "LOWSFO": "KSFO",
    "HIGHMIA": "KMIA", "LOWMIA": "KMIA",
    "HIGHBOS": "KBOS", "LOWBOS": "KBOS",
    "HIGHSEA": "KSEA", "LOWSEA": "KSEA",
    "HIGHDCA": "KDCA", "LOWDCA": "KDCA",
    "HIGHMSP": "KMSP", "LOWMSP": "KMSP",
    "HIGHLAS": "KLAS", "LOWLAS": "KLAS",
}


# --- NWS Bias Correction Table ---

# Hardcoded seasonal NWS bias table (°F).
# Negative = NWS runs warm (over-forecasts temperature).
# Positive = NWS runs cold (under-forecasts temperature).
#
# These are documented biases from the NWS forecast system:
# - Winter minimum forecasts: NWS underestimates radiative cooling during
#   cold high-pressure events, producing a warm bias of 2-6°F.
# - Summer maximum forecasts: generally within ±1°F for most stations.
# - Transition seasons: variable, station-dependent.
#
# Keys: (target, month) -> bias in °F
# target is "max" or "min"
# This table is overridden by actual station history when available.

HARDCODED_BIAS_TABLE: dict[tuple[str, int], float] = {
    # Winter min bias (Dec, Jan, Feb) — warm bias 2-6°F
    ("min", 12): -4.0,
    ("min", 1): -4.0,
    ("min", 2): -3.0,
    # Spring min (Mar, Apr, May) — moderate warm bias
    ("min", 3): -2.0,
    ("min", 4): -1.5,
    ("min", 5): -1.0,
    # Summer min (Jun, Jul, Aug) — minimal bias
    ("min", 6): -0.5,
    ("min", 7): -0.5,
    ("min", 8): -0.5,
    # Fall min (Sep, Oct, Nov) — increasing warm bias
    ("min", 9): -1.0,
    ("min", 10): -2.0,
    ("min", 11): -3.0,
    # Summer max (Jun, Jul, Aug) — within ±1°F
    ("max", 6): 0.5,
    ("max", 7): 0.5,
    ("max", 8): 0.5,
    # Winter max (Dec, Jan, Feb) — slight cold bias
    ("max", 12): 1.0,
    ("max", 1): 1.0,
    ("max", 2): 0.5,
    # Spring max (Mar, Apr, May) — minimal
    ("max", 3): 0.0,
    ("max", 4): 0.0,
    ("max", 5): 0.0,
    # Fall max (Sep, Oct, Nov) — minimal
    ("max", 9): 0.0,
    ("max", 10): 0.0,
    ("max", 11): 0.5,
}

# Station-specific overrides (populated from historical analysis)
STATION_BIAS_OVERRIDES: dict[tuple[str, str, int], float] = {
    # Phoenix summer max: NWS slightly under-forecasts extreme heat
    ("KPHX", "max", 6): 1.0,
    ("KPHX", "max", 7): 1.5,
    ("KPHX", "max", 8): 1.0,
    # Miami winter min: less radiative cooling bias due to marine influence
    ("KMIA", "min", 12): -1.5,
    ("KMIA", "min", 1): -1.5,
    ("KMIA", "min", 2): -1.0,
    # Denver winter: high altitude amplifies radiative cooling underestimate
    ("KDEN", "min", 12): -5.0,
    ("KDEN", "min", 1): -6.0,
    ("KDEN", "min", 2): -4.0,
}


# --- Settlement Intelligence Engine ---


class SettlementIntelligence:
    """Converts calibrated temperature forecasts into settlement probabilities.

    This class bridges the gap between what the model predicts (continuous
    temperature) and what the market settles on (a specific data product
    with rounding rules and time conventions).

    The key corrections applied:
        1. ASOS F->C->F rounding pipeline — Monte Carlo simulation
        2. DST observation window — midnight LST vs LDT
        3. NWS bias — seasonal station-specific corrections
        4. Market structure parsing — regex extraction of settlement rules

    Usage:
        si = SettlementIntelligence()
        prob = si.compute_settlement_probability(
            calibrated_forecast=forecast,
            market=market,
            station="KNYC",
            target_date=date(2024, 7, 15),
        )
        print(f"P(YES) = {prob.p_yes:.3f} (raw: {prob.p_yes_raw:.3f})")
    """

    def __init__(self, monte_carlo_n: int = 10_000, rng_seed: int = 42):
        """Initialize the settlement intelligence engine.

        Args:
            monte_carlo_n: Number of Monte Carlo draws for rounding correction.
                10,000 gives < 0.2% sampling error.
            rng_seed: Seed for reproducible Monte Carlo results.
        """
        self._mc_n = monte_carlo_n
        self._rng = np.random.default_rng(rng_seed)

    def compute_settlement_probability(
        self,
        calibrated_forecast: CalibratedForecast,
        market: KalshiMarket,
        station: str,
        target_date: date,
    ) -> SettlementProbability:
        """Main method: convert calibrated forecast into P(market settles YES).

        Steps:
            1. Parse market structure to identify threshold and comparison type
            2. Compute raw probability from calibrated Gaussian
            3. Apply ASOS rounding correction via Monte Carlo
            4. Apply DST observation window correction
            5. Apply station-specific NWS bias correction
            6. Return adjusted probability with all component breakdowns

        Args:
            calibrated_forecast: EMOS-calibrated Gaussian forecast.
            market: Kalshi market object (title + ticker used for parsing).
            station: ICAO station code (e.g., "KNYC").
            target_date: Date the market settles on.

        Returns:
            SettlementProbability with final p_yes and all adjustments.
        """
        # Step 1: Parse market structure
        structure = self.parse_kalshi_market_structure(market)
        if not structure.station_icao:
            structure.station_icao = station

        threshold_f = structure.threshold_f
        is_max = structure.market_type == "high_temp"
        target = "max" if is_max else "min"

        # Step 2: Raw probability from calibrated distribution
        if structure.comparison == ComparisonType.ABOVE:
            p_raw = calibrated_forecast.prob_above(threshold_f)
        elif structure.comparison == ComparisonType.BELOW:
            p_raw = calibrated_forecast.prob_below(threshold_f)
        else:
            p_raw = calibrated_forecast.prob_in_range(
                threshold_f,
                structure.threshold_upper_f or threshold_f + 10,
            )

        # Step 3: ASOS rounding correction
        if structure.comparison == ComparisonType.RANGE and structure.threshold_upper_f is not None:
            # For bracket markets, compute P(lower <= ASOS_reported <= upper)
            # using Monte Carlo with the ASOS rounding pipeline
            p_rounded = self.apply_asos_range_correction(
                threshold_f, structure.threshold_upper_f, calibrated_forecast,
            )
        elif structure.comparison == ComparisonType.BELOW:
            # For BELOW markets, p_yes = P(ASOS <= threshold).
            # Use strict_inequality=True to get P(ASOS > threshold),
            # then 1 - P(ASOS > threshold) = P(ASOS <= threshold).
            p_rounded = 1.0 - self.apply_asos_rounding_correction(
                threshold_f, calibrated_forecast, strict_inequality=True,
            )
        else:
            # ABOVE: p_yes = P(ASOS >= threshold) — directly from MC
            p_rounded = self.apply_asos_rounding_correction(
                threshold_f, calibrated_forecast,
            )
        rounding_adj = p_rounded - p_raw

        # Step 4: DST observation window
        uncertainty_reasons: list[str] = []
        dst_adj = 0.0
        is_high_uncertainty = False

        try:
            window_start, window_end = self.get_dst_observation_window(
                station, target_date,
            )
            tz = self._get_station_timezone(station)
            if tz:
                local_dt = datetime(
                    target_date.year, target_date.month, target_date.day,
                    tzinfo=ZoneInfo(tz),
                )
                # Check if DST is active on this date
                utc_offset = local_dt.utcoffset()
                std_offset = local_dt.replace(month=1).utcoffset()
                if utc_offset != std_offset:
                    # DST is active — the observation window extends
                    dst_adj = 0.005 if is_max else -0.005

                # Check for fall-back (DST end) — high uncertainty
                day_before = target_date - timedelta(days=1)
                local_before = datetime(
                    day_before.year, day_before.month, day_before.day,
                    tzinfo=ZoneInfo(tz),
                )
                if local_before.utcoffset() != local_dt.utcoffset():
                    if local_before.utcoffset() and local_dt.utcoffset():
                        if local_before.utcoffset() > local_dt.utcoffset():
                            # Fall-back: clocks go back, hour is doubled
                            is_high_uncertainty = True
                            uncertainty_reasons.append(
                                "DST fall-back transition: doubled hour creates "
                                "ambiguous temperature attribution"
                            )
                            dst_adj = 0.01 if is_max else -0.01
                        else:
                            # Spring-forward: hour is lost
                            uncertainty_reasons.append(
                                "DST spring-forward: one hour lost from "
                                "observation window"
                            )
        except Exception as e:
            logger.warning(f"DST window computation failed for {station}: {e}")
            uncertainty_reasons.append(f"DST computation error: {e}")

        # Step 5: NWS bias correction
        bias_correction = self.get_nws_bias_correction(
            station, target, target_date.month,
        )
        # Convert bias to probability adjustment using local gradient of the CDF
        sigma = calibrated_forecast.sigma_cal
        if sigma > 0:
            from scipy.stats import norm as _norm
            pdf_at_threshold = _norm.pdf(
                threshold_f, loc=calibrated_forecast.mu_cal, scale=sigma,
            )
            if structure.comparison == ComparisonType.ABOVE:
                bias_adj = -bias_correction * pdf_at_threshold
            else:
                # BELOW: p_yes = P(X < threshold). A shift of delta changes
                # p_yes by -delta * pdf(threshold). bias_correction = NWS - actual,
                # so delta = -bias_correction → change = bias_correction * pdf.
                # But the correct derivation: warm bias (bias_correction < 0) means
                # actual is colder → P(below) increases → bias_adj must be positive.
                # -bias_correction * pdf gives +adj for negative bias_correction.
                bias_adj = -bias_correction * pdf_at_threshold
        else:
            bias_adj = 0.0

        # Combine adjustments
        p_yes = p_rounded + dst_adj + bias_adj
        p_yes = max(0.001, min(0.999, p_yes))

        expected_settlement = calibrated_forecast.mu_cal + bias_correction

        return SettlementProbability(
            p_yes=p_yes,
            p_yes_raw=p_raw,
            rounding_adj=rounding_adj,
            dst_adj=dst_adj,
            bias_adj=bias_adj,
            is_high_uncertainty=is_high_uncertainty,
            uncertainty_reasons=uncertainty_reasons,
            expected_settlement_f=expected_settlement,
        )

    def apply_asos_rounding_correction(
        self,
        threshold_f: float,
        calibrated_forecast: CalibratedForecast,
        strict_inequality: bool = False,
    ) -> float:
        """Compute P(observed_f >= threshold_f) accounting for ASOS rounding.

        The ASOS rounding pipeline:
            1. True temperature is continuous (in Fahrenheit)
            2. Sensor converts to Celsius: C = (F - 32) * 5/9
            3. Rounded to nearest 0.1C: C_rounded = round(C, 1)
            4. Converted back to Fahrenheit: F_back = C_rounded * 9/5 + 32
            5. Rounded to nearest integer: F_reported = round(F_back)

        This creates a non-trivial mapping. For example:
            - 84.9F -> 29.39C -> 29.4C -> 84.92F -> 85F: EXCEEDS 85!
            - 84.8F -> 29.33C -> 29.3C -> 84.74F -> 85F: still rounds to 85!
            - 84.6F -> 29.22C -> 29.2C -> 84.56F -> 85F: rounds to 85!
            - 84.4F -> 29.11C -> 29.1C -> 84.38F -> 84F: MISS

        This means the effective threshold is NOT exactly at the integer boundary.

        Implementation:
            Draw N=10,000 samples from the calibrated Gaussian, apply the
            exact ASOS rounding pipeline to each, count how many round to
            or above the threshold.

        Args:
            threshold_f: The threshold in Fahrenheit (e.g., 85).
            calibrated_forecast: The EMOS-calibrated Gaussian distribution.
            strict_inequality: If True, use strict > instead of >=. Used for
                BELOW markets so that 1 - P(ASOS > threshold) = P(ASOS <= threshold).

        Returns:
            Empirical probability P(ASOS_reported >= threshold_f) (or P(> threshold_f)
            if strict_inequality=True).
        """
        mu = calibrated_forecast.mu_cal
        sigma = calibrated_forecast.sigma_cal

        if sigma <= 0:
            # Degenerate: point mass
            reported = self._asos_round(mu)
            if strict_inequality:
                return 1.0 if reported > threshold_f else 0.0
            return 1.0 if reported >= threshold_f else 0.0

        # Draw Monte Carlo samples from the calibrated distribution
        samples_f = self._rng.normal(mu, sigma, size=self._mc_n)

        # Apply the ASOS rounding pipeline to each sample
        # Step 1: F -> C
        samples_c = (samples_f - 32.0) * 5.0 / 9.0
        # Step 2: Round to nearest 0.1C
        samples_c_rounded = np.round(samples_c, 1)
        # Step 3: C -> F
        samples_f_back = samples_c_rounded * 9.0 / 5.0 + 32.0
        # Step 4: Round to nearest integer F
        samples_f_reported = np.round(samples_f_back)

        # Count exceedances
        if strict_inequality:
            n_exceed = np.sum(samples_f_reported > threshold_f)
        else:
            n_exceed = np.sum(samples_f_reported >= threshold_f)
        return float(n_exceed / self._mc_n)

    def apply_asos_range_correction(
        self,
        lower_f: float,
        upper_f: float,
        calibrated_forecast: CalibratedForecast,
    ) -> float:
        """Compute P(lower_f <= ASOS_reported <= upper_f) with ASOS rounding.

        For bracket markets (e.g., "73-74°F"), we need the probability that
        the ASOS-rounded temperature falls within the bracket range.

        Args:
            lower_f: Lower bound of the bracket (e.g., 73.0).
            upper_f: Upper bound of the bracket (e.g., 74.0).
            calibrated_forecast: The EMOS-calibrated Gaussian distribution.

        Returns:
            Empirical probability P(lower_f <= ASOS_reported <= upper_f).
        """
        mu = calibrated_forecast.mu_cal
        sigma = calibrated_forecast.sigma_cal

        if sigma <= 0:
            reported = self._asos_round(mu)
            return 1.0 if lower_f <= reported <= upper_f else 0.0

        # Draw Monte Carlo samples
        samples_f = self._rng.normal(mu, sigma, size=self._mc_n)

        # Apply ASOS rounding pipeline
        samples_c = (samples_f - 32.0) * 5.0 / 9.0
        samples_c_rounded = np.round(samples_c, 1)
        samples_f_back = samples_c_rounded * 9.0 / 5.0 + 32.0
        samples_f_reported = np.round(samples_f_back)

        # Count samples within the bracket range
        n_in_range = np.sum(
            (samples_f_reported >= lower_f) & (samples_f_reported <= upper_f)
        )
        return float(n_in_range / self._mc_n)

    @staticmethod
    def _asos_round(temp_f: float) -> float:
        """Apply ASOS rounding to a single Fahrenheit temperature.

        Returns the integer F value that ASOS would report.
        """
        temp_c = (temp_f - 32.0) * 5.0 / 9.0
        temp_c_rounded = round(temp_c, 1)
        temp_f_back = temp_c_rounded * 9.0 / 5.0 + 32.0
        return round(temp_f_back)

    def get_dst_observation_window(
        self,
        station: str,
        target_date: date,
    ) -> tuple[datetime, datetime]:
        """Return (window_start_utc, window_end_utc) for the observation period.

        The NWS CLI always uses Local Standard Time (LST) for day boundaries,
        regardless of whether DST is active:

        Non-DST period:
            Window = midnight LST to midnight LST (24-hour period)

        DST active:
            Window = midnight LST (= 1:00 AM LDT) to midnight LST next day
            This is still 24 hours in LST, but in clock time during DST it
            starts at 1:00 AM and ends at 1:00 AM the next day.

        WARNING: During spring-forward (DST start), one hour is lost from the
        observation window. During fall-back (DST end), one hour is doubled,
        creating ambiguous attribution. Fall-back weeks are flagged as
        HIGH_UNCERTAINTY.

        Args:
            station: ICAO station code.
            target_date: The date for which we want the observation window.

        Returns:
            Tuple of (window_start_utc, window_end_utc) as timezone-aware datetimes.
        """
        tz_name = self._get_station_timezone(station)
        if not tz_name:
            logger.warning(f"Unknown timezone for {station}, assuming America/New_York")
            tz_name = "America/New_York"

        tz = ZoneInfo(tz_name)

        # Get the standard time UTC offset for this station.
        # We use January 1 as a reference date that's always in standard time.
        jan1 = datetime(target_date.year, 1, 1, tzinfo=tz)
        std_utc_offset = jan1.utcoffset()

        # The observation window is midnight-to-midnight in LOCAL STANDARD TIME.
        # Convert to UTC by subtracting the STANDARD time offset (not current offset).
        window_start_lst = datetime(
            target_date.year, target_date.month, target_date.day,
            0, 0, 0,
        )
        next_day = target_date + timedelta(days=1)
        window_end_lst = datetime(
            next_day.year, next_day.month, next_day.day,
            0, 0, 0,
        )

        # Convert from LST to UTC: UTC = LST - standard_offset
        window_start_utc = (
            window_start_lst.replace(tzinfo=timezone.utc) - std_utc_offset
        )
        window_end_utc = (
            window_end_lst.replace(tzinfo=timezone.utc) - std_utc_offset
        )

        return window_start_utc, window_end_utc

    def get_nws_bias_correction(
        self,
        station: str,
        target: str,
        month: int,
    ) -> float:
        """Return the historical NWS forecast bias in degrees F.

        The bias is defined as (NWS_forecast - actual_observation), so:
        - Negative value: NWS runs warm (over-forecasts temperature)
        - Positive value: NWS runs cold (under-forecasts temperature)

        First checks station-specific overrides, then falls back to the
        generic seasonal table. This table should be overridden over time
        by actual station history as the bot collects data.

        Args:
            station: ICAO station code.
            target: "max" or "min".
            month: Month number (1-12).

        Returns:
            Bias correction in degrees F.
        """
        # Check station-specific overrides first
        key = (station, target, month)
        if key in STATION_BIAS_OVERRIDES:
            return STATION_BIAS_OVERRIDES[key]

        # Fall back to generic seasonal table
        generic_key = (target, month)
        return HARDCODED_BIAS_TABLE.get(generic_key, 0.0)

    def parse_kalshi_market_structure(
        self,
        market: KalshiMarket,
    ) -> MarketStructure:
        """Extract the settlement rule from a Kalshi market definition.

        Parses market titles and tickers to determine:
        - threshold_f: the temperature threshold
        - comparison: ABOVE, BELOW, or RANGE
        - station_icao: the weather station
        - market_type: "high_temp" or "low_temp"

        Kalshi weather market titles follow patterns like:
            "Will the high temp in NYC exceed 85F on [date]?"
            "Will the low temp in Chicago be below 32F on [date]?"

        Tickers follow patterns like:
            HIGH{CITY}-{DATE}-T{THRESHOLD}
            LOW{CITY}-{DATE}-T{THRESHOLD}

        Args:
            market: KalshiMarket object with title and ticker.

        Returns:
            MarketStructure with parsed fields.
        """
        title = market.title.lower() if market.title else ""
        ticker = market.ticker.upper() if market.ticker else ""

        # Defaults
        threshold_f = 0.0
        threshold_upper_f: Optional[float] = None
        comparison = ComparisonType.ABOVE
        station_icao = ""
        market_type = "high_temp"
        target_date_parsed = None

        # --- Parse from ticker first (more reliable) ---
        # Pattern: [KX]HIGH{CITY}-{DATE}-T{THRESHOLD} or B{MIDPOINT}
        # Examples: KXHIGHNY-26APR16-T91, HIGHNY-26APR16-T85, KXHIGHNY-26APR16-B88.5
        ticker_match = re.match(
            r"(?:KX)?(HIGH|LOW)(\w+)-(\d{2}[A-Z]{3}\d{2}|\d{8})-([TB])(\d+(?:\.\d+)?)",
            ticker,
        )
        if ticker_match:
            hl = ticker_match.group(1)
            city_code = ticker_match.group(2)
            date_str = ticker_match.group(3)
            strike_type = ticker_match.group(4)  # T for threshold, B for bracket
            threshold_str = ticker_match.group(5)

            market_type = "high_temp" if hl == "HIGH" else "low_temp"
            if strike_type == "B":
                # Bracket market: B88.5 means midpoint of 1°F range
                # e.g., B73.5 = "73-74°F", B88.5 = "88-89°F"
                # Lower bound = midpoint - 0.5, upper bound = midpoint + 0.5
                comparison = ComparisonType.RANGE
                midpoint = float(threshold_str)
                threshold_f = midpoint - 0.5   # lower bound (e.g., 73.0)
                threshold_upper_f = midpoint + 0.5  # upper bound (e.g., 74.0)
            elif strike_type == "T":
                # Threshold market: direction (above/below) must be parsed
                # from the title because the ticker alone doesn't encode it.
                # Kalshi titles use "<X°" for below and ">X°" for above.
                # Examples:
                #   KXHIGHLAX-26APR17-T78: "Will the high temp in LA be <78°"
                #   KXHIGHLAX-26APR17-T85: "Will the high temp in LA be >85°"
                threshold_f = float(threshold_str)
                raw_title = market.title or ""
                threshold_int = str(int(threshold_f))
                if f"<{threshold_int}" in raw_title:
                    comparison = ComparisonType.BELOW
                elif f">{threshold_int}" in raw_title:
                    comparison = ComparisonType.ABOVE
                elif "<" in raw_title:
                    comparison = ComparisonType.BELOW
                elif ">" in raw_title:
                    comparison = ComparisonType.ABOVE
                else:
                    # Last resort: default based on HIGH/LOW prefix
                    comparison = ComparisonType.ABOVE if hl == "HIGH" else ComparisonType.BELOW
                    logger.warning(
                        f"T-type market {market.ticker} has no </> in title "
                        f"'{raw_title}', defaulting to {comparison.value}"
                    )

            # Resolve station from ticker prefix
            prefix = hl + city_code
            station_icao = TICKER_PREFIX_TO_ICAO.get(prefix, "")

            # Parse date
            try:
                if len(date_str) == 8:
                    target_date_parsed = date(
                        int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]),
                    )
                else:
                    # Format: 15JUL24
                    from datetime import datetime as _dt
                    target_date_parsed = _dt.strptime(date_str, "%d%b%y").date()
            except (ValueError, IndexError):
                pass

        # --- Fallback: Parse from title ---
        if threshold_f == 0.0 and title:
            # Extract threshold
            temp_match = re.search(
                r"(\d+)\s*(?:°?\s*f|degrees?\s*(?:fahrenheit)?)", title,
            )
            if temp_match:
                threshold_f = float(temp_match.group(1))

            # Determine comparison type
            if any(w in title for w in ["exceed", "above", "over", "higher", "high"]):
                comparison = ComparisonType.ABOVE
                market_type = "high_temp"
            elif any(w in title for w in ["below", "under", "lower", "low"]):
                comparison = ComparisonType.BELOW
                market_type = "low_temp"
            elif "between" in title or "range" in title:
                comparison = ComparisonType.RANGE

            # Extract city/station
            for city_key, icao in CITY_TO_ICAO.items():
                if city_key in title:
                    station_icao = icao
                    break

            # Extract date from title
            date_match = re.search(
                r"on\s+(\w+\s+\d{1,2}(?:,?\s*\d{4})?)", title,
            )
            if date_match:
                try:
                    from datetime import datetime as _dt
                    date_text = date_match.group(1).strip()
                    for fmt in ("%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y"):
                        try:
                            target_date_parsed = _dt.strptime(date_text, fmt).date()
                            break
                        except ValueError:
                            continue
                except (ValueError, IndexError):
                    pass

        return MarketStructure(
            threshold_f=threshold_f,
            comparison=comparison,
            settlement_source=SettlementSource.NWS_CLI,
            station_icao=station_icao,
            target_date=target_date_parsed,
            market_type=market_type,
            threshold_upper_f=threshold_upper_f,
        )

    @staticmethod
    def _get_station_timezone(station: str) -> str | None:
        """Get the timezone string for a station ICAO code."""
        tz_map = {
            "KNYC": "America/New_York",
            "KMDW": "America/Chicago",
            "KHOU": "America/Chicago",
            "KPHX": "America/Phoenix",
            "KDFW": "America/Chicago",
            "KDEN": "America/Denver",
            "KATL": "America/New_York",
            "KLAX": "America/Los_Angeles",
            "KSFO": "America/Los_Angeles",
            "KMIA": "America/New_York",
            "KBOS": "America/New_York",
            "KSEA": "America/Los_Angeles",
            "KDCA": "America/New_York",
            "KMSP": "America/Chicago",
            "KLAS": "America/Los_Angeles",
        }
        return tz_map.get(station)

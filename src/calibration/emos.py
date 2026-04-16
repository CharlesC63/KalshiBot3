"""
Ensemble Model Output Statistics (EMOS) Calibration Engine.

This is the most mathematically important component of KalshiBot 3.0.

WHAT IS EMOS?
    Raw NWP ensembles are almost always **underdispersed** — they are overconfident.
    The ensemble spread (standard deviation across members) is too narrow relative
    to actual forecast error. EMOS corrects this by fitting a parametric distribution
    (Gaussian in our case) where:

        mu_calibrated  = a + b * mu_ensemble         ... (1)
        sigma_calibrated^2 = max(epsilon, c + d * sigma_ensemble^2)  ... (2)

    Parameters (a, b, c, d) are estimated by minimizing the Continuous Ranked
    Probability Score (CRPS) over a rolling training window of 30 days.

WHY CRPS?
    The CRPS is defined as:
        CRPS(F, y) = integral from -inf to +inf of (F(x) - 1(x >= y))^2 dx

    where F is the forecast CDF and y is the verifying observation. CRPS has
    desirable properties:
    1. It jointly penalizes mean bias (captured by a) and spread bias (captured by c, d)
    2. It's a strictly proper scoring rule (optimal score achieved only by the true distribution)
    3. For a Gaussian distribution, it has a closed-form expression (fast to compute)
    4. It has the same units as the forecast variable (°F), making it interpretable

WHY DOES THIS MATTER FOR TRADING?
    If a market prices YES at 30¢ but your calibrated model says the true probability
    is 37%, that's 7 cents of edge. But if your model is uncalibrated and overconfident,
    your "37%" might really only be 30% — and you have no edge at all.
    EMOS makes your probability estimates trustworthy.

KEY INSIGHTS:
    - The 'a' parameter absorbs systematic model bias (e.g., NWS warm bias in winter)
    - The 'b' parameter captures conditional bias (does the model under/overreact to signals?)
    - The 'c' and 'd' parameters correct for underdispersion
    - After calibration, a reliability diagram should show points on the diagonal

IMPLEMENTATION NOTES:
    - We use scipy.optimize.minimize with L-BFGS-B for bounded optimization
    - The CRPS for a Gaussian has a closed-form (from properscoring library)
    - Training window is rolling 30 days to track seasonal changes in model behavior
    - Online updating (EMOSOnlineUpdater) avoids expensive full refits
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from scipy.optimize import minimize
from scipy.stats import norm

from config.settings import settings


# --- Data Classes ---


@dataclass
class EMOSParams:
    """Fitted EMOS parameters for a single station/target combination.

    Attributes:
        a: Intercept for mean correction. Absorbs systematic bias.
            If a > 0, model consistently forecasts too cold.
            If a < 0, model consistently forecasts too warm.
        b: Slope for mean correction. Should be close to 1.0.
            If b < 1, model overreacts to signals (needs damping).
            If b > 1, model underreacts (needs amplification).
        c: Intercept for variance correction. Minimum variance floor.
        d: Slope for variance correction. Should be > 1 if underdispersed.
        fitted_date: When these parameters were last fitted.
        station: Station ICAO code.
        training_n: Number of training samples used.
        crps_score: CRPS achieved on training data (for monitoring).
    """

    a: float = 0.0
    b: float = 1.0
    c: float = 1.0
    d: float = 1.0
    fitted_date: str = ""
    station: str = ""
    training_n: int = 0
    crps_score: float = float("inf")


@dataclass
class CalibratedForecast:
    """Output of the EMOS calibrator — a calibrated Gaussian distribution.

    Provides both the distribution parameters and convenience methods
    for computing probabilities needed by the trading system.

    Attributes:
        mu_cal: Calibrated mean temperature in °F.
        sigma_cal: Calibrated standard deviation in °F.
        params_used: The EMOSParams that produced this forecast.
        valid_date: The date this forecast is for.
        station: Station ICAO code.
        grand_ensemble_mean: Raw grand ensemble mean (pre-calibration).
        grand_ensemble_std: Raw grand ensemble std (pre-calibration).
    """

    mu_cal: float
    sigma_cal: float
    params_used: EMOSParams
    valid_date: str = ""
    station: str = ""
    grand_ensemble_mean: float = 0.0
    grand_ensemble_std: float = 0.0

    @property
    def mean(self) -> float:
        """Alias for mu_cal — used by alpha signals."""
        return self.mu_cal

    @property
    def std(self) -> float:
        """Alias for sigma_cal — used by alpha signals."""
        return self.sigma_cal

    def prob_above(self, threshold: float) -> float:
        """P(temperature > threshold) from calibrated Gaussian.

        This is the key function for "Will the high exceed X?" markets.
        """
        if self.sigma_cal <= 0:
            return 1.0 if self.mu_cal > threshold else 0.0
        return float(1.0 - norm.cdf(threshold, loc=self.mu_cal, scale=self.sigma_cal))

    def prob_below(self, threshold: float) -> float:
        """P(temperature < threshold) from calibrated Gaussian.

        This is the key function for "Will the low be below X?" markets.
        """
        if self.sigma_cal <= 0:
            return 1.0 if self.mu_cal < threshold else 0.0
        return float(norm.cdf(threshold, loc=self.mu_cal, scale=self.sigma_cal))

    def prob_in_range(self, low: float, high: float) -> float:
        """P(low <= temperature <= high) from calibrated Gaussian."""
        return self.prob_above(low) - self.prob_above(high)

    def quantile(self, p: float) -> float:
        """Inverse CDF — the temperature at the p-th percentile."""
        return float(norm.ppf(p, loc=self.mu_cal, scale=self.sigma_cal))


@dataclass
class CalibrationHealth:
    """Health report for a station's EMOS calibration.

    Used by the online updater to decide if parameters need refitting.

    Attributes:
        station: Station ICAO code.
        target: "max" or "min".
        current_crps: Rolling CRPS over recent observations.
        baseline_crps: CRPS when parameters were last fitted.
        bias: Mean (forecast - observation) in °F.
        reliability_score: 0-1 score from reliability diagram analysis.
        status: "GREEN", "YELLOW", or "RED".
        reason: Human-readable status explanation.
    """

    station: str = ""
    target: str = ""
    current_crps: float = 0.0
    baseline_crps: float = 0.0
    bias: float = 0.0
    reliability_score: float = 1.0
    status: str = "GREEN"
    reason: str = ""


@dataclass
class RefitDecision:
    """Decision output from the online updater about whether to refit."""

    should_refit: bool = False
    reason: str = ""
    window_update_pct: float = 0.0
    crps_degradation_pct: float = 0.0


# --- CRPS Helper ---

# Minimum variance to prevent numerical issues
_EPSILON = 0.01


def _crps_gaussian(mu: float, sigma: float, observation: float) -> float:
    """Closed-form CRPS for a Gaussian distribution.

    CRPS(N(mu, sigma^2), y) = sigma * [z * (2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi)]

    where z = (y - mu) / sigma, Phi is the standard normal CDF, phi is the PDF.

    This is much faster than numerical integration and mathematically exact.
    """
    if sigma <= 0:
        return abs(mu - observation)

    z = (observation - mu) / sigma
    crps = sigma * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(crps)


def _crps_gaussian_batch(
    mus: np.ndarray,
    sigmas: np.ndarray,
    observations: np.ndarray,
) -> np.ndarray:
    """Vectorized CRPS computation for arrays of forecasts and observations."""
    sigmas = np.maximum(sigmas, _EPSILON)
    z = (observations - mus) / sigmas
    crps = sigmas * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return crps


# --- EMOS Calibrator ---


class EMOSCalibrator:
    """Ensemble Model Output Statistics (EMOS) calibrator.

    Fits a Gaussian predictive distribution:
        mu_cal = a + b * mu_ens
        sigma_cal^2 = max(epsilon, c + d * sigma_ens^2)

    Parameters (a, b, c, d) are estimated per-station by minimizing
    Continuous Ranked Probability Score (CRPS) using scipy.optimize.minimize
    with L-BFGS-B method. Training uses a rolling 30-day window of
    verifying METAR observations.

    Key insight: The 'a' parameter absorbs systematic model bias (e.g., NWS warm
    bias in winter). The 'c' and 'd' parameters correct for underdispersion.
    After calibration, a reliability diagram should show points on the diagonal.
    """

    def fit(
        self,
        ensemble_means: np.ndarray,
        ensemble_stds: np.ndarray,
        observations: np.ndarray,
    ) -> EMOSParams:
        """Fit EMOS parameters by minimizing CRPS via L-BFGS-B.

        Args:
            ensemble_means: shape (N,) — one per training day.
            ensemble_stds: shape (N,) — ensemble spread per training day.
            observations: shape (N,) — verifying temperature in °F.

        Returns:
            Fitted EMOSParams (a, b, c, d).

        Theory:
            We minimize the mean CRPS over the training window:
                argmin_{a,b,c,d} (1/N) * sum_i CRPS(N(a + b*mu_i, max(eps, c + d*s_i^2)), y_i)

            The L-BFGS-B optimizer handles box constraints:
            - b constrained to [0.5, 1.5] (slope shouldn't deviate wildly)
            - c constrained to [epsilon, 100] (minimum variance floor)
            - d constrained to [0.1, 10] (variance scaling)
            - a is unconstrained (bias can be anything)
        """
        n = len(observations)
        if n < 5:
            logger.warning(f"Only {n} training samples, returning default params")
            return EMOSParams(training_n=n)

        ensemble_means = np.asarray(ensemble_means, dtype=np.float64)
        ensemble_stds = np.asarray(ensemble_stds, dtype=np.float64)
        observations = np.asarray(observations, dtype=np.float64)

        # Initial guess: no bias correction, slight underdispersion correction
        x0 = np.array([0.0, 1.0, 1.0, 1.5])

        def objective(params):
            a, b, c, d = params
            mus = a + b * ensemble_means
            sigmas_sq = np.maximum(_EPSILON, c + d * ensemble_stds**2)
            sigmas = np.sqrt(sigmas_sq)
            crps_values = _crps_gaussian_batch(mus, sigmas, observations)
            return float(np.mean(crps_values))

        bounds = [
            (-20.0, 20.0),  # a: bias term
            (0.5, 1.5),     # b: mean slope
            (_EPSILON, 100.0),  # c: variance intercept
            (0.1, 10.0),    # d: variance slope
        ]

        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-10},
        )

        if not result.success:
            logger.warning(f"EMOS optimization did not converge: {result.message}")

        a, b, c, d = result.x
        crps_score = float(result.fun)

        logger.debug(
            f"EMOS fit: a={a:.4f}, b={b:.4f}, c={c:.4f}, d={d:.4f}, "
            f"CRPS={crps_score:.4f}, n={n}"
        )

        return EMOSParams(
            a=float(a),
            b=float(b),
            c=float(c),
            d=float(d),
            fitted_date=date.today().isoformat(),
            training_n=n,
            crps_score=crps_score,
        )

    def predict(
        self,
        ensemble_mean: float,
        ensemble_std: float,
        params: EMOSParams,
    ) -> CalibratedForecast:
        """Apply fitted parameters to produce a calibrated Gaussian distribution.

        Args:
            ensemble_mean: Grand ensemble mean temperature in °F.
            ensemble_std: Grand ensemble standard deviation in °F.
            params: Fitted EMOS parameters.

        Returns:
            CalibratedForecast with mu_cal, sigma_cal, and probability methods.
        """
        mu_cal = params.a + params.b * ensemble_mean
        sigma_sq = max(_EPSILON, params.c + params.d * ensemble_std**2)
        sigma_cal = np.sqrt(sigma_sq)

        return CalibratedForecast(
            mu_cal=float(mu_cal),
            sigma_cal=float(sigma_cal),
            params_used=params,
            grand_ensemble_mean=ensemble_mean,
            grand_ensemble_std=ensemble_std,
        )

    def score(
        self,
        ensemble_means: np.ndarray,
        ensemble_stds: np.ndarray,
        observations: np.ndarray,
        params: EMOSParams,
    ) -> dict:
        """Compute verification metrics for the calibrated forecasts.

        Returns dict with:
            - crps: Mean CRPS (lower is better, 0 is perfect).
            - brier_scores: Brier score at multiple thresholds (70, 75, 80, 85, 90, 95, 32°F).
            - reliability: For each probability bin, what fraction of events occurred.
            - sharpness: Mean forecast uncertainty (lower = more confident).
            - bias: Mean (forecast - observation).
        """
        ensemble_means = np.asarray(ensemble_means, dtype=np.float64)
        ensemble_stds = np.asarray(ensemble_stds, dtype=np.float64)
        observations = np.asarray(observations, dtype=np.float64)

        # Apply calibration
        mus = params.a + params.b * ensemble_means
        sigmas_sq = np.maximum(_EPSILON, params.c + params.d * ensemble_stds**2)
        sigmas = np.sqrt(sigmas_sq)

        # CRPS
        crps_values = _crps_gaussian_batch(mus, sigmas, observations)
        mean_crps = float(np.mean(crps_values))

        # Bias
        bias = float(np.mean(mus - observations))

        # Sharpness (mean sigma — lower means more confident forecasts)
        sharpness = float(np.mean(sigmas))

        # Brier scores at key thresholds
        thresholds = [32, 70, 75, 80, 85, 90, 95]
        brier_scores = {}
        for t in thresholds:
            forecast_probs = 1.0 - norm.cdf(t, loc=mus, scale=sigmas)
            outcomes = (observations >= t).astype(float)
            brier = float(np.mean((forecast_probs - outcomes) ** 2))
            brier_scores[f"{t}F"] = brier

        # Reliability diagram
        reliability = {}
        for t in [80]:  # Use 80°F as representative threshold
            forecast_probs = 1.0 - norm.cdf(t, loc=mus, scale=sigmas)
            outcomes = (observations >= t).astype(float)

            bin_edges = np.arange(0, 1.1, 0.1)
            for i in range(len(bin_edges) - 1):
                lo, hi = bin_edges[i], bin_edges[i + 1]
                mask = (forecast_probs >= lo) & (forecast_probs < hi)
                if mask.sum() > 0:
                    bin_label = f"{int(lo*100)}-{int(hi*100)}%"
                    reliability[bin_label] = float(outcomes[mask].mean())

        return {
            "crps": mean_crps,
            "bias": bias,
            "sharpness": sharpness,
            "brier_scores": brier_scores,
            "reliability": reliability,
        }


# --- Persistence Layer ---


class EMOSParamStore:
    """Persists and loads EMOS parameters to/from disk.

    Parameters are saved as JSON files in data/emos_params/{station}_{target}.json.
    This allows the bot to restart without losing its calibration state.
    """

    def __init__(self, base_dir: str | Path | None = None):
        if base_dir is None:
            base_dir = Path(__file__).resolve().parent.parent.parent / "data" / "emos_params"
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, station: str, target: str) -> Path:
        return self.base_dir / f"{station}_{target}.json"

    def save(self, station: str, target: str, params: EMOSParams) -> None:
        """Save EMOS parameters to disk.

        Args:
            station: ICAO code (e.g., "KJFK").
            target: "max" or "min".
            params: Fitted parameters to persist.
        """
        params.station = station
        path = self._path(station, target)
        data = asdict(params)
        data["_saved_at"] = datetime.utcnow().isoformat()
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.debug(f"Saved EMOS params for {station}/{target} to {path}")

    def load(self, station: str, target: str) -> EMOSParams | None:
        """Load EMOS parameters from disk.

        Args:
            station: ICAO code.
            target: "max" or "min".

        Returns:
            EMOSParams if file exists, None otherwise.
        """
        path = self._path(station, target)
        if not path.exists():
            return None

        with open(path) as f:
            data = json.load(f)

        # Remove non-param fields
        data.pop("_saved_at", None)
        return EMOSParams(**{k: v for k, v in data.items() if k in EMOSParams.__dataclass_fields__})

    def needs_refit(
        self,
        station: str,
        target: str,
        max_age_hours: int = 6,
    ) -> bool:
        """Check if parameters need refitting.

        Returns True if:
        - No parameters exist
        - Parameters are older than max_age_hours

        Args:
            station: ICAO code.
            target: "max" or "min".
            max_age_hours: Maximum age before refit is needed (default: 6).

        Returns:
            True if parameters should be refit.
        """
        params = self.load(station, target)
        if params is None:
            return True

        if not params.fitted_date:
            return True

        try:
            fitted = date.fromisoformat(params.fitted_date)
            age_days = (date.today() - fitted).days
            if age_days * 24 > max_age_hours:
                return True
        except ValueError:
            return True

        return False


# --- Online Updating ---


class EMOSOnlineUpdater:
    """Incrementally updates EMOS parameters as new observations arrive.

    Rather than full refit every 6 hours (expensive), this tracks a rolling
    window of (ensemble_mean, ensemble_std, observation) tuples and triggers
    refit only when the window has updated by 20%+ or the CRPS has degraded
    by 15%+ from baseline.

    This is the 'online calibrator' concept: the system continuously monitors
    its own calibration quality and self-corrects. This is critical because
    model biases shift seasonally and the bot must adapt.
    """

    def __init__(
        self,
        calibrator: EMOSCalibrator | None = None,
        window_days: int | None = None,
    ):
        self._calibrator = calibrator or EMOSCalibrator()
        self._window_days = window_days or settings.EMOS_TRAINING_WINDOW_DAYS

        # Rolling windows per (station, target)
        self._windows: dict[str, dict] = {}

    def _key(self, station: str, target: str) -> str:
        return f"{station}_{target}"

    def _get_window(self, station: str, target: str) -> dict:
        key = self._key(station, target)
        if key not in self._windows:
            self._windows[key] = {
                "ensemble_means": [],
                "ensemble_stds": [],
                "observations": [],
                "baseline_crps": None,
                "current_params": None,
                "n_since_refit": 0,
                "n_at_refit": 0,
            }
        return self._windows[key]

    def add_observation(
        self,
        station: str,
        target: str,
        ensemble_mean: float,
        ensemble_std: float,
        observed: float,
    ) -> RefitDecision:
        """Add a new verified data point and decide if refit is needed.

        This is called each time a METAR observation verifies a forecast.
        The method maintains a rolling window and checks two refit triggers:
        1. Window has updated by 20%+ since last refit
        2. CRPS has degraded by 15%+ from baseline

        Args:
            station: ICAO station code.
            target: "max" or "min".
            ensemble_mean: Ensemble forecast mean in °F.
            ensemble_std: Ensemble forecast std in °F.
            observed: Actual observed temperature in °F.

        Returns:
            RefitDecision indicating whether to refit and why.
        """
        window = self._get_window(station, target)

        # Add to rolling window (trim to window_days)
        window["ensemble_means"].append(ensemble_mean)
        window["ensemble_stds"].append(ensemble_std)
        window["observations"].append(observed)

        # Trim to window size
        max_size = self._window_days
        for key in ["ensemble_means", "ensemble_stds", "observations"]:
            if len(window[key]) > max_size:
                window[key] = window[key][-max_size:]

        window["n_since_refit"] += 1

        # Check refit triggers
        decision = RefitDecision()

        # Trigger 1: 20% new data since last refit
        n_at_refit = window["n_at_refit"]
        if n_at_refit > 0:
            update_pct = window["n_since_refit"] / n_at_refit
            decision.window_update_pct = update_pct
            if update_pct >= 0.20:
                decision.should_refit = True
                decision.reason = (
                    f"Window updated {update_pct:.0%} since last refit "
                    f"({window['n_since_refit']} new obs)"
                )
        else:
            # No previous refit — refit if we have enough data
            if len(window["observations"]) >= 10:
                decision.should_refit = True
                decision.reason = "Initial fit (no previous parameters)"

        # Trigger 2: CRPS degradation > 15%
        if window["current_params"] and window["baseline_crps"] is not None:
            means = np.array(window["ensemble_means"])
            stds = np.array(window["ensemble_stds"])
            obs = np.array(window["observations"])

            params = window["current_params"]
            mus = params.a + params.b * means
            sigmas = np.sqrt(np.maximum(_EPSILON, params.c + params.d * stds**2))
            current_crps = float(np.mean(_crps_gaussian_batch(mus, sigmas, obs)))

            baseline = window["baseline_crps"]
            if baseline > 0:
                degradation = (current_crps - baseline) / baseline
                decision.crps_degradation_pct = degradation
                if degradation >= 0.15:
                    decision.should_refit = True
                    decision.reason = (
                        f"CRPS degraded {degradation:.0%} "
                        f"(current={current_crps:.3f}, baseline={baseline:.3f})"
                    )

        # Perform refit if triggered
        if decision.should_refit and len(window["observations"]) >= 10:
            means = np.array(window["ensemble_means"])
            stds = np.array(window["ensemble_stds"])
            obs = np.array(window["observations"])

            new_params = self._calibrator.fit(means, stds, obs)
            new_params.station = station

            window["current_params"] = new_params
            window["baseline_crps"] = new_params.crps_score
            window["n_since_refit"] = 0
            window["n_at_refit"] = len(window["observations"])

            logger.info(
                f"EMOS refit for {station}/{target}: "
                f"a={new_params.a:.3f}, b={new_params.b:.3f}, "
                f"CRPS={new_params.crps_score:.3f}, reason={decision.reason}"
            )

        return decision

    def get_calibration_health(
        self,
        station: str,
        target: str,
    ) -> CalibrationHealth:
        """Get current calibration health for a station.

        Returns a CalibrationHealth with status:
        - GREEN: calibration is good
        - YELLOW: bias > 1.5°F (potential issue)
        - RED: CRPS degraded > 15% from baseline (needs refit)
        """
        window = self._get_window(station, target)
        health = CalibrationHealth(station=station, target=target)

        if not window["observations"] or window["current_params"] is None:
            health.status = "YELLOW"
            health.reason = "No calibration data available"
            return health

        means = np.array(window["ensemble_means"])
        stds = np.array(window["ensemble_stds"])
        obs = np.array(window["observations"])
        params = window["current_params"]

        # Compute current metrics
        mus = params.a + params.b * means
        sigmas = np.sqrt(np.maximum(_EPSILON, params.c + params.d * stds**2))
        crps_values = _crps_gaussian_batch(mus, sigmas, obs)

        health.current_crps = float(np.mean(crps_values))
        health.baseline_crps = window["baseline_crps"] or health.current_crps
        health.bias = float(np.mean(mus - obs))

        # Determine status
        if health.baseline_crps > 0:
            degradation = (health.current_crps - health.baseline_crps) / health.baseline_crps
            if degradation > 0.15:
                health.status = "RED"
                health.reason = f"CRPS degraded {degradation:.0%} from baseline"
                return health

        if abs(health.bias) > 1.5:
            health.status = "YELLOW"
            health.reason = f"Bias of {health.bias:.1f}°F exceeds 1.5°F threshold"
            return health

        health.status = "GREEN"
        health.reason = "Calibration is healthy"
        return health


# --- Grand Ensemble Aggregation ---


def aggregate_grand_ensemble(
    gfs_members: np.ndarray,    # shape (31,)
    aigefs_members: np.ndarray,  # shape (31,)
    ifs_members: np.ndarray,     # shape (51,)
    aifs_members: np.ndarray,    # shape (51,)
    weights: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Combine all 164 members into a single grand ensemble mean and spread.

    Returns (grand_mean_f, grand_std_f) in Fahrenheit.

    Note: Simply concatenating all 164 members and taking mean/std is the
    simplest approach. More sophisticated: weight each model system by its
    recent CRPS score so that better-performing models get more weight.
    Implement both and use weighted by default, equal-weight as fallback.

    Args:
        gfs_members: GFS ensemble values, shape (31,) in °F.
        aigefs_members: AI-GFS ensemble values, shape (31,) in °F.
        ifs_members: ECMWF IFS ensemble values, shape (51,) in °F.
        aifs_members: ECMWF AIFS ensemble values, shape (51,) in °F.
        weights: Optional dict mapping model name to CRPS-based weight.
            If None, uses equal weighting.

    Returns:
        (grand_mean_f, grand_std_f) tuple in Fahrenheit.
    """
    if weights is None:
        # Equal weighting: simply concatenate all members
        all_members = np.concatenate([gfs_members, aigefs_members, ifs_members, aifs_members])
        return float(np.mean(all_members)), float(np.std(all_members, ddof=1))

    # Weighted aggregation by model CRPS
    model_data = {
        "gfs": gfs_members,
        "aigefs": aigefs_members,
        "ifs": ifs_members,
        "aifs": aifs_members,
    }

    # Normalize weights
    total_weight = sum(weights.get(m, 1.0) for m in model_data)
    if total_weight <= 0:
        total_weight = len(model_data)  # fallback to equal

    weighted_mean = 0.0
    weighted_var = 0.0
    for model_name, members in model_data.items():
        w = weights.get(model_name, 1.0) / total_weight
        model_mean = float(np.mean(members))
        model_var = float(np.var(members, ddof=1))
        weighted_mean += w * model_mean
        weighted_var += w * (model_var + model_mean**2)

    weighted_var -= weighted_mean**2
    weighted_std = float(np.sqrt(max(0.0, weighted_var)))

    return float(weighted_mean), weighted_std

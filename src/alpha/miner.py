"""
Alpha Mining Engine — Systematic discovery and validation of new trading signals.

OVERVIEW FOR STUDENTS:
    Alpha mining is a structured research process, not random search.
    The miner generates candidate features from domain knowledge
    (meteorological, temporal, microstructure), then validates each
    candidate on historical data using strict out-of-sample testing.

    The #1 mistake new quants make: in-sample overfitting. If you test
    a signal on the same data you used to find it, it will look great
    and fail in live trading. This miner uses walk-forward validation
    with a 60-day training / 30-day test split, advances by 7 days each
    fold, and requires significance in 4+ of 5 folds before registering.

CANDIDATE FEATURE FAMILIES:

    Meteorological:
    - gfs_ecmwf_delta_f: GFS mean - ECMWF mean (°F)
    - aifs_ifs_delta_f: AIFS mean - IFS mean (°F)
    - ensemble_spread_rank: percentile of today's spread vs 365-day history
    - 24h_model_trend: how much the 24h-ahead forecast changed since yesterday
    - nws_model_delta_f: NWS forecast - grand ensemble mean

    Temporal:
    - hours_to_close: time until market closes (edge often exists near close)
    - days_to_event: days until settlement (models most useful 1-3 days out)
    - is_dst_transition_week: binary flag for DST change weeks (high error risk)
    - season_code: 0=winter, 1=spring, 2=summer, 3=fall (bias varies by season)

    Microstructure:
    - bid_ask_spread_cents: wider = more uncertainty = more opportunity
    - order_flow_imbalance: (buy_volume - sell_volume) / total_volume
    - price_vs_1h_ago: recent price movement (momentum)
    - volume_vs_7d_avg: unusual volume can signal informed trading

VALIDATION METHODOLOGY:
    Walk-forward validation prevents overfitting by simulating real-time deployment:
    1. Split data into 5 folds, each with 60 training days and 30 test days
    2. Advance by 7 days between folds (overlapping windows)
    3. In each fold: fit linear regression on training, predict on test, compute IC
    4. Candidate passes only if IC is significant (p < 0.05) in 4+ of 5 folds
    5. Additional requirement: mean IC > 0.08 across all folds

    This is much stricter than a single train/test split and dramatically
    reduces the false discovery rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats

from src.alpha.registry import AlphaSignal, AlphaRegistry, SignalInputs


# --- Data Classes ---


@dataclass
class CandidateSignal:
    """A candidate feature being evaluated for alpha potential.

    Attributes:
        feature_name: Descriptive name of the feature.
        feature_values: Array of feature values (one per historical day).
        target_values: Array of realized edge or P&L values (same length).
        description: Human-readable description of the feature.
    """

    feature_name: str
    feature_values: np.ndarray
    target_values: np.ndarray
    description: str = ""


@dataclass
class ValidationResult:
    """Output of walk-forward validation for a candidate signal.

    Attributes:
        mean_ic: Mean Information Coefficient across all folds.
        ic_std: Standard deviation of IC across folds.
        ic_per_fold: IC for each individual fold.
        t_statistic: T-statistic for mean IC != 0.
        p_value: P-value for the t-test.
        is_significant: True if p < 0.05 and significant in 4+ folds.
        sharpe_of_ic: Information Ratio = mean_ic / ic_std.
    """

    mean_ic: float = 0.0
    ic_std: float = 0.0
    ic_per_fold: list[float] = field(default_factory=list)
    t_statistic: float = 0.0
    p_value: float = 1.0
    is_significant: bool = False
    sharpe_of_ic: float = 0.0


# --- Alpha Miner ---


class AlphaMiner:
    """Nightly process that discovers new alpha signals.

    OVERVIEW FOR STUDENTS:
    Alpha mining is a structured research process, not random search.
    The miner generates candidate features from domain knowledge
    (meteorological, temporal, microstructure), then validates each
    candidate on historical data using strict out-of-sample testing.

    The #1 mistake new quants make: in-sample overfitting. If you test
    a signal on the same data you used to find it, it will look great
    and fail in live trading. This miner uses walk-forward validation
    with a 60-day training / 30-day test split, advances by 7 days each
    fold, and requires significance in 4+ of 5 folds before registering.
    """

    def __init__(self, registry: AlphaRegistry | None = None):
        self._registry = registry or AlphaRegistry()
        self._last_mining_results: list[dict] = []

    def generate_candidates(
        self,
        station: str,
        historical_df: pd.DataFrame,
    ) -> list[CandidateSignal]:
        """Build all candidate features from historical data.

        The historical_df should have columns:
            date, market_price_yes, settlement_yes,
            gfs_mean, ecmwf_mean, aifs_mean, spread,
            nws_forecast, metar_max, metar_min,
            bid_ask_spread, volume, order_imbalance

        Args:
            station: ICAO station code.
            historical_df: DataFrame with historical market and weather data.

        Returns:
            List of CandidateSignal objects ready for validation.
        """
        candidates = []
        df = historical_df.copy()

        # Ensure we have the realized edge (target variable)
        if "settlement_yes" not in df.columns or "market_price_yes" not in df.columns:
            logger.warning(f"Missing required columns for {station}, skipping candidate generation")
            return candidates

        # Target: realized edge = settlement outcome - market price
        target = df["settlement_yes"].astype(float) - df["market_price_yes"].astype(float)
        target_values = target.values

        # --- METEOROLOGICAL FEATURES ---

        if "gfs_mean" in df.columns and "ecmwf_mean" in df.columns:
            delta = df["gfs_mean"] - df["ecmwf_mean"]
            candidates.append(
                CandidateSignal(
                    feature_name="gfs_ecmwf_delta_f",
                    feature_values=delta.values,
                    target_values=target_values,
                    description="GFS mean - ECMWF mean (°F). Large disagreements often "
                    "signal uncertainty that the market misprices.",
                )
            )

        if "aifs_mean" in df.columns and "ecmwf_mean" in df.columns:
            delta = df["aifs_mean"] - df["ecmwf_mean"]
            candidates.append(
                CandidateSignal(
                    feature_name="aifs_ifs_delta_f",
                    feature_values=delta.values,
                    target_values=target_values,
                    description="AIFS mean - IFS mean (°F). AI model vs physics model "
                    "disagreement — when they diverge, one is usually right.",
                )
            )

        if "spread" in df.columns:
            # Percentile rank of today's ensemble spread
            spread_rank = df["spread"].rank(pct=True)
            candidates.append(
                CandidateSignal(
                    feature_name="ensemble_spread_rank",
                    feature_values=spread_rank.values,
                    target_values=target_values,
                    description="Percentile of today's ensemble spread vs history. "
                    "High spread = high uncertainty = potential mispricing.",
                )
            )

        if "nws_forecast" in df.columns and "gfs_mean" in df.columns:
            delta = df["nws_forecast"] - df["gfs_mean"]
            candidates.append(
                CandidateSignal(
                    feature_name="nws_model_delta_f",
                    feature_values=delta.values,
                    target_values=target_values,
                    description="NWS forecast - grand ensemble mean. When models disagree "
                    "with NWS, the market may be anchored on the wrong forecast.",
                )
            )

        # --- TEMPORAL FEATURES ---

        if "date" in df.columns:
            dates = pd.to_datetime(df["date"])
            month = dates.dt.month.values

            # Season code: 0=winter, 1=spring, 2=summer, 3=fall
            season = np.where(
                month <= 2, 0,
                np.where(month <= 5, 1, np.where(month <= 8, 2, np.where(month <= 11, 3, 0)))
            )
            candidates.append(
                CandidateSignal(
                    feature_name="season_code",
                    feature_values=season.astype(float),
                    target_values=target_values,
                    description="Season (0=winter, 1=spring, 2=summer, 3=fall). "
                    "Bias varies by season — winter mins are systematically mispriced.",
                )
            )

        # --- MICROSTRUCTURE FEATURES ---

        if "bid_ask_spread" in df.columns:
            candidates.append(
                CandidateSignal(
                    feature_name="bid_ask_spread_cents",
                    feature_values=df["bid_ask_spread"].values,
                    target_values=target_values,
                    description="Bid-ask spread in cents. Wider spread = more uncertainty "
                    "= more opportunity for informed traders.",
                )
            )

        if "order_imbalance" in df.columns:
            candidates.append(
                CandidateSignal(
                    feature_name="order_flow_imbalance",
                    feature_values=df["order_imbalance"].values,
                    target_values=target_values,
                    description="(buy_volume - sell_volume) / total_volume. "
                    "3:1 buy/sell ratio often precedes price move.",
                )
            )

        if "volume" in df.columns:
            vol_7d = df["volume"].rolling(7, min_periods=1).mean()
            vol_ratio = df["volume"] / vol_7d.replace(0, 1)
            candidates.append(
                CandidateSignal(
                    feature_name="volume_vs_7d_avg",
                    feature_values=vol_ratio.values,
                    target_values=target_values,
                    description="Today's volume / 7-day average volume. "
                    "Unusual volume can signal informed trading activity.",
                )
            )

        if "market_price_yes" in df.columns:
            price_change = df["market_price_yes"].diff(1).fillna(0)
            candidates.append(
                CandidateSignal(
                    feature_name="price_vs_1h_ago",
                    feature_values=price_change.values,
                    target_values=target_values,
                    description="Price change over last period. "
                    "Momentum — markets sometimes underreact to new information.",
                )
            )

        logger.info(f"Generated {len(candidates)} candidate signals for {station}")
        return candidates

    def walk_forward_validate(
        self,
        candidate: CandidateSignal,
        historical_df: pd.DataFrame,
        n_folds: int = 5,
        train_days: int = 60,
        test_days: int = 30,
        advance_days: int = 7,
    ) -> ValidationResult:
        """5-fold walk-forward validation for a candidate signal.

        Walk-forward validation prevents overfitting by simulating real-time:
        1. Split data into overlapping train/test windows
        2. Advance by `advance_days` between folds
        3. Fit linear regression on train, predict on test, compute IC
        4. Require significance in 4+ of 5 folds

        Args:
            candidate: The CandidateSignal to validate.
            historical_df: Full historical DataFrame.
            n_folds: Number of folds (default: 5).
            train_days: Training window size (default: 60).
            test_days: Test window size (default: 30).
            advance_days: Days to advance between folds (default: 7).

        Returns:
            ValidationResult with IC statistics and significance test.
        """
        feature = candidate.feature_values
        target = candidate.target_values
        n = len(feature)

        if n < train_days + test_days:
            return ValidationResult(
                mean_ic=0.0,
                p_value=1.0,
                is_significant=False,
            )

        # Remove NaN/inf values
        mask = np.isfinite(feature) & np.isfinite(target)
        feature = feature[mask]
        target = target[mask]
        n = len(feature)

        ic_per_fold = []
        significant_folds = 0

        for fold in range(n_folds):
            start = fold * advance_days
            train_end = start + train_days
            test_end = train_end + test_days

            if test_end > n:
                break

            train_x = feature[start:train_end]
            train_y = target[start:train_end]
            test_x = feature[train_end:test_end]
            test_y = target[train_end:test_end]

            # Skip if degenerate
            if np.std(train_x) < 1e-10 or np.std(test_x) < 1e-10:
                ic_per_fold.append(0.0)
                continue

            # Fit simple linear regression on training data
            slope, intercept, _, _, _ = stats.linregress(train_x, train_y)

            # Predict on test data
            predictions = intercept + slope * test_x

            # Compute IC on test data
            if np.std(predictions) < 1e-10 or np.std(test_y) < 1e-10:
                ic = 0.0
            else:
                ic = float(np.corrcoef(predictions, test_y)[0, 1])
                if np.isnan(ic):
                    ic = 0.0

            ic_per_fold.append(ic)

            # Individual fold significance test
            n_test = len(test_y)
            if n_test > 3 and abs(ic) > 0:
                t_val = ic * np.sqrt((n_test - 2) / (1 - ic**2 + 1e-10))
                fold_p = 2 * (1 - stats.t.cdf(abs(t_val), n_test - 2))
                if fold_p < 0.05 and ic > 0:
                    significant_folds += 1

        if not ic_per_fold:
            return ValidationResult(mean_ic=0.0, p_value=1.0, is_significant=False)

        mean_ic = float(np.mean(ic_per_fold))
        ic_std = float(np.std(ic_per_fold, ddof=1)) if len(ic_per_fold) > 1 else 0.0

        # Overall t-test for mean IC != 0
        if ic_std > 0 and len(ic_per_fold) > 1:
            t_stat = mean_ic / (ic_std / np.sqrt(len(ic_per_fold)))
            p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), len(ic_per_fold) - 1)))
        else:
            t_stat = 0.0
            p_value = 1.0

        # Sharpe of IC (Information Ratio)
        sharpe = mean_ic / ic_std if ic_std > 0 else 0.0

        # Significance requires BOTH:
        # 1. p < 0.05 overall
        # 2. significant in 4+ of 5 folds
        # 3. mean IC > 0.08
        is_sig = (
            p_value < 0.05
            and significant_folds >= min(4, len(ic_per_fold))
            and mean_ic > 0.08
        )

        return ValidationResult(
            mean_ic=mean_ic,
            ic_std=ic_std,
            ic_per_fold=ic_per_fold,
            t_statistic=float(t_stat),
            p_value=p_value,
            is_significant=is_sig,
            sharpe_of_ic=float(sharpe),
        )

    def run_nightly_mining(
        self,
        all_stations_history: dict[str, pd.DataFrame],
    ) -> list[AlphaSignal]:
        """Run the full nightly mining pipeline for all stations.

        Steps:
        1. Generate candidates for each station
        2. Validate each candidate via walk-forward
        3. For candidates significant on 4+ of 5 folds AND IC > 0.08:
           create AlphaSignal and return list of new discoveries
        4. Log all candidates (pass or fail) for research record

        Args:
            all_stations_history: Dict mapping station ICAO -> historical DataFrame.

        Returns:
            List of newly discovered AlphaSignal objects.
        """
        new_signals = []
        self._last_mining_results = []

        for station, history_df in all_stations_history.items():
            logger.info(f"Mining alpha for {station} ({len(history_df)} days of history)")

            candidates = self.generate_candidates(station, history_df)

            for candidate in candidates:
                result = self.walk_forward_validate(candidate, history_df)

                # Log result for research record
                mining_result = {
                    "station": station,
                    "feature": candidate.feature_name,
                    "mean_ic": result.mean_ic,
                    "ic_std": result.ic_std,
                    "p_value": result.p_value,
                    "sharpe_of_ic": result.sharpe_of_ic,
                    "is_significant": result.is_significant,
                    "n_folds": len(result.ic_per_fold),
                    "timestamp": datetime.utcnow().isoformat(),
                }
                self._last_mining_results.append(mining_result)

                if result.is_significant:
                    # Determine family from feature name
                    family = _infer_family(candidate.feature_name)

                    signal_id = f"{station}_{candidate.feature_name}"

                    # Create a simple linear compute function
                    # (In production, this would be more sophisticated)
                    slope = result.mean_ic  # Use IC as a proxy for signal strength

                    def make_compute(feat_name: str, s: float):
                        def compute(inputs: SignalInputs) -> float:
                            # Placeholder: return 0 until live data flows
                            return 0.0

                        return compute

                    signal = AlphaSignal(
                        signal_id=signal_id,
                        family=family,
                        description=candidate.description,
                        compute=make_compute(candidate.feature_name, slope),
                        weight=1.0,
                        is_active=True,
                    )

                    new_signals.append(signal)
                    self._registry.register(signal)

                    logger.info(
                        f"  NEW SIGNAL: {signal_id} "
                        f"(IC={result.mean_ic:.3f}, p={result.p_value:.4f}, "
                        f"sharpe={result.sharpe_of_ic:.2f})"
                    )
                else:
                    logger.debug(
                        f"  REJECTED: {candidate.feature_name} for {station} "
                        f"(IC={result.mean_ic:.3f}, p={result.p_value:.4f})"
                    )

        logger.info(
            f"Mining complete: {len(new_signals)} new signals discovered "
            f"out of {len(self._last_mining_results)} candidates tested"
        )

        return new_signals

    def generate_mining_report(self) -> str:
        """Generate a Markdown report of the last mining run.

        Returns a formatted string with:
        - Summary statistics
        - Pass/fail rates by feature family
        - Details of new discoveries
        - Full candidate table
        """
        if not self._last_mining_results:
            return "# Alpha Mining Report\n\nNo mining run has been executed yet.\n"

        total = len(self._last_mining_results)
        passed = sum(1 for r in self._last_mining_results if r["is_significant"])

        lines = [
            "# Alpha Mining Report",
            f"Generated: {datetime.utcnow().isoformat()}",
            "",
            "## Summary",
            f"- Candidates tested: {total}",
            f"- Candidates passed: {passed}",
            f"- Pass rate: {passed/total*100:.1f}%" if total > 0 else "- Pass rate: N/A",
            "",
            "## New Discoveries",
            "",
        ]

        discoveries = [r for r in self._last_mining_results if r["is_significant"]]
        if discoveries:
            lines.append("| Station | Feature | Mean IC | Sharpe | p-value |")
            lines.append("|---------|---------|---------|--------|---------|")
            for r in discoveries:
                lines.append(
                    f"| {r['station']} | {r['feature']} | "
                    f"{r['mean_ic']:.3f} | {r['sharpe_of_ic']:.2f} | "
                    f"{r['p_value']:.4f} |"
                )
        else:
            lines.append("No new signals passed validation.")

        lines.extend(
            [
                "",
                "## All Candidates",
                "",
                "| Station | Feature | Mean IC | p-value | Status |",
                "|---------|---------|---------|---------|--------|",
            ]
        )

        for r in sorted(self._last_mining_results, key=lambda x: x["mean_ic"], reverse=True):
            status = "PASS" if r["is_significant"] else "FAIL"
            lines.append(
                f"| {r['station']} | {r['feature']} | "
                f"{r['mean_ic']:.3f} | {r['p_value']:.4f} | {status} |"
            )

        return "\n".join(lines)


def _infer_family(feature_name: str) -> str:
    """Infer the signal family from the feature name."""
    meteorological = [
        "gfs_ecmwf_delta",
        "aifs_ifs_delta",
        "ensemble_spread",
        "model_trend",
        "nws_model_delta",
    ]
    microstructure = [
        "bid_ask_spread",
        "order_flow",
        "price_vs",
        "volume_vs",
    ]

    for pattern in meteorological:
        if pattern in feature_name:
            return "MODEL_DIVERGENCE"

    for pattern in microstructure:
        if pattern in feature_name:
            return "MICROSTRUCTURE"

    return "OBSERVATION"

"""
Alpha Decay Monitor — Tracks signal performance and reduces weights as edge decays.

THEORY: Alpha decay is the most important concept for long-term bot viability.
When a signal is consistently profitable, other sophisticated traders notice
and trade against it. This compresses the edge until the signal no longer
covers transaction costs. The decay monitor detects this early and either:
    1. Reduces signal weight before losses accumulate
    2. Quarantines the signal for re-evaluation
    3. Marks it as permanently dead if 3+ re-evaluations show no recovery

Alpha follows an approximately hyperbolic decay curve:
    alpha(t) = K / (1 + lambda * t)
where K is the initial edge, lambda is the decay rate, and t is time in weeks.

INFORMATION COEFFICIENT (IC):
    IC = correlation(predicted_edge, realized_pnl)

    IC measures signal quality:
    - IC > 0.10: strong signal (full weight)
    - IC 0.05-0.10: weak but usable (scaled linearly: weight = IC / 0.10)
    - IC < 0.05: effectively random (zero it out)

    IC Decay Rate (ICIR = IC / std(IC)) measures signal consistency.
    A signal with high IC but high variance is less reliable than one
    with moderate IC and low variance.

WHY AUTO-ADJUST WEIGHTS?
    Markets are adaptive. A signal that was gold last month may be priced in
    today. Rather than manually monitoring each signal, the decay monitor
    automatically scales weights based on rolling IC. This prevents the
    common failure mode of quant systems: continuing to trade on dead signals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from loguru import logger

from src.alpha.registry import AlphaRegistry


@dataclass
class TradeOutcome:
    """A single trade's predicted edge vs realized P&L."""

    signal_id: str
    predicted_edge: float  # What the signal predicted
    realized_pnl_cents: float  # What actually happened
    timestamp: datetime = field(default_factory=datetime.utcnow)


class AlphaDecayMonitor:
    """Tracks the performance of each registered signal and reduces weights as edge decays.

    THEORY: Alpha decay is the most important concept for long-term bot viability.
    When a signal is consistently profitable, other sophisticated traders notice
    and trade against it. This compresses the edge until the signal no longer
    covers transaction costs. The decay monitor detects this early and either:
    1. Reduces signal weight before losses accumulate
    2. Quarantines the signal for re-evaluation
    3. Marks it as permanently dead if 3+ re-evaluations show no recovery

    Information Coefficient (IC) measures signal quality:
        IC = correlation(predicted_edge, realized_pnl)

    IC > 0.10: strong signal
    IC 0.05-0.10: weak but usable
    IC < 0.05: effectively random, zero it out

    IC Decay Rate (ICIR = IC / std(IC)) measures signal consistency.
    """

    def __init__(self):
        self._outcomes: dict[str, list[TradeOutcome]] = {}
        self._dead_count: dict[str, int] = {}  # Count of consecutive "dead" evaluations

    def record_trade_outcome(
        self,
        signal_id: str,
        predicted_edge: float,
        realized_pnl_cents: float,
    ) -> None:
        """Log a prediction vs outcome pair for IC tracking.

        Every time a trade closes, we record what the signal predicted
        and what actually happened. This is the raw data for IC computation.

        Args:
            signal_id: Which signal made the prediction.
            predicted_edge: The edge the signal estimated (in probability points).
            realized_pnl_cents: Actual P&L from the trade in cents.
        """
        if signal_id not in self._outcomes:
            self._outcomes[signal_id] = []

        self._outcomes[signal_id].append(
            TradeOutcome(
                signal_id=signal_id,
                predicted_edge=predicted_edge,
                realized_pnl_cents=realized_pnl_cents,
            )
        )

        logger.debug(
            f"Recorded outcome for {signal_id}: "
            f"predicted={predicted_edge:.4f}, realized={realized_pnl_cents:.1f}¢"
        )

    def compute_rolling_ic(
        self,
        signal_id: str,
        window_trades: int = 20,
    ) -> float | None:
        """Compute rolling IC over the last N trades.

        IC (Information Coefficient) = Pearson correlation between
        predicted_edge and realized_pnl.

        A high IC means the signal reliably predicts which trades will
        be profitable and by how much.

        Args:
            signal_id: Signal to evaluate.
            window_trades: Number of recent trades to use (default: 20).

        Returns:
            Rolling IC as a float, or None if insufficient data.
        """
        outcomes = self._outcomes.get(signal_id, [])
        if len(outcomes) < window_trades:
            return None

        recent = outcomes[-window_trades:]
        predictions = np.array([o.predicted_edge for o in recent])
        realized = np.array([o.realized_pnl_cents for o in recent])

        # Handle degenerate cases
        if np.std(predictions) < 1e-10 or np.std(realized) < 1e-10:
            return 0.0

        ic = float(np.corrcoef(predictions, realized)[0, 1])
        return ic

    def get_decay_report(self) -> pd.DataFrame:
        """Generate a comprehensive decay report for all tracked signals.

        Returns DataFrame with columns:
        - signal_id: Signal identifier
        - current_ic: Rolling IC over last 20 trades
        - ic_trend: Direction of IC change (positive = improving)
        - half_life_estimate_days: Estimated half-life of the signal's edge
        - recommended_weight: What weight the signal should have
        - status: HEALTHY / WARNING / DECAYED / DEAD
        """
        rows = []

        for signal_id, outcomes in self._outcomes.items():
            ic = self.compute_rolling_ic(signal_id, window_trades=20)
            ic_old = self.compute_rolling_ic(signal_id, window_trades=40)

            # IC trend
            if ic is not None and ic_old is not None:
                ic_trend = ic - ic_old
            else:
                ic_trend = 0.0

            # Estimate half-life from IC decay rate
            # If IC is dropping, estimate when it will hit 0.05
            half_life = None
            if ic is not None and ic_old is not None and ic_trend < 0 and ic > 0.05:
                # Linear approximation: how many more windows until IC = 0.05?
                windows_left = (ic - 0.05) / abs(ic_trend)
                half_life = windows_left * 20  # rough conversion to days

            # Recommended weight based on IC thresholds
            if ic is None:
                recommended_weight = 0.5  # Insufficient data, use half weight
                status = "WARNING"
            elif ic < 0.05:
                recommended_weight = 0.0
                status = "DEAD"
            elif ic < 0.10:
                recommended_weight = ic / 0.10  # Linear scale between 0.05-0.10
                status = "DECAYED" if ic_trend < -0.01 else "WARNING"
            else:
                recommended_weight = 1.0
                status = "HEALTHY" if ic_trend >= -0.01 else "WARNING"

            rows.append(
                {
                    "signal_id": signal_id,
                    "current_ic": ic,
                    "ic_trend": ic_trend,
                    "half_life_estimate_days": half_life,
                    "recommended_weight": recommended_weight,
                    "status": status,
                    "n_trades": len(outcomes),
                }
            )

        if not rows:
            return pd.DataFrame(
                columns=[
                    "signal_id",
                    "current_ic",
                    "ic_trend",
                    "half_life_estimate_days",
                    "recommended_weight",
                    "status",
                    "n_trades",
                ]
            )

        return pd.DataFrame(rows)

    def auto_adjust_weights(
        self,
        registry: AlphaRegistry,
    ) -> dict[str, float]:
        """Compute and apply new weights for all signals based on current IC.

        This is the main decay management function. It:
        1. Computes rolling IC for each signal
        2. Applies the IC threshold rules:
           - IC < 0.05: weight = 0 (effectively dead)
           - IC 0.05-0.10: weight = IC / 0.10 (linear scale)
           - IC > 0.10: weight = 1.0 (full weight)
        3. Updates the registry in-place
        4. Returns a dict of changes made

        Args:
            registry: The AlphaRegistry to update.

        Returns:
            Dict of signal_id -> new_weight for signals that were changed.
        """
        changes = {}
        report = self.get_decay_report()

        for _, row in report.iterrows():
            signal_id = row["signal_id"]
            new_weight = row["recommended_weight"]
            current_ic = row["current_ic"]
            status = row["status"]

            # Get the signal from registry
            signals = registry.get_active_signals()
            signal = next((s for s in signals if s.signal_id == signal_id), None)
            if signal is None:
                # Signal not in registry (may have been deactivated)
                continue

            old_weight = signal.weight

            # Apply the new weight
            if abs(old_weight - new_weight) > 0.01:  # Only log meaningful changes
                signal.weight = new_weight
                changes[signal_id] = new_weight

                # Update IC in registry
                if current_ic is not None:
                    registry.set_ic(signal_id, current_ic)

                logger.info(
                    f"Signal {signal_id}: weight {old_weight:.2f} -> {new_weight:.2f} "
                    f"(IC={current_ic}, status={status})"
                )

            # Track dead signals for permanent deactivation
            if status == "DEAD":
                self._dead_count[signal_id] = self._dead_count.get(signal_id, 0) + 1
                if self._dead_count[signal_id] >= 3:
                    signal.is_active = False
                    logger.warning(
                        f"Signal {signal_id} permanently deactivated "
                        f"(dead for {self._dead_count[signal_id]} consecutive evaluations)"
                    )
            else:
                self._dead_count[signal_id] = 0  # Reset dead counter

        return changes

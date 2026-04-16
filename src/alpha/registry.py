"""
Alpha Signal Registry — Discovers, stores, and combines trading signals.

WHAT IS ALPHA?
    In quantitative trading, "alpha" refers to any signal that provides a
    statistical edge above what the market already prices in. In weather
    prediction markets, alpha comes from three sources:

    1. MODEL_DIVERGENCE: Edge from disagreement between model families.
       When different models disagree, markets often price a compromise,
       but the better-calibrated model is usually right.

       Signals:
       - GFS vs ECMWF divergence: when they disagree > 2°F, markets often
         price a compromise — bet the direction the better-calibrated model points
       - AIFS vs IFS divergence: AI model vs physics model disagreement
       - Model-NWS divergence: when all models disagree with NWS forecast

    2. OBSERVATION: Edge from real-time data not yet priced in.
       The market prices off of forecasts, but observations reveal what's
       actually happening right now.

       Signals:
       - METAR momentum: temperature trending up/down faster than models expected
       - OMO 6-hour max: reveals the day's likely high before market knows it
       - SPECI trigger: special observations often signal unusual conditions
       - DST window: late-night temperatures incorrectly attributed by naive traders

    3. MICROSTRUCTURE: Edge from orderbook behavior.
       The orderbook reveals information about what other traders know or believe.

       Signals:
       - Stale market: bid-ask spread > 8¢ suggests price discovery lag
       - Order imbalance: 3:1 buy/sell ratio often precedes price move
       - Size clustering: institutional-sized orders signal informed trading

HOW SIGNALS COMBINE:
    Each signal independently estimates an edge in probability points
    (e.g., +0.07 means model thinks true prob is 7pp above market).
    The AlphaRegistry combines them using a weighted average where
    weights = signal_weight * signal_IC (Information Coefficient).
    This gives more influence to historically reliable signals.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable, ClassVar

import numpy as np
from loguru import logger

from src.ingestion.kalshi import Orderbook
from src.calibration.emos import CalibratedForecast


# --- Enums and Data Classes ---


class SignalFamily(str, Enum):
    """The three families of alpha signals.

    Each family captures edge from a fundamentally different information source.
    Diversification across families is important — if all your edge comes from
    one source, a single market regime change can wipe you out.
    """

    MODEL_DIVERGENCE = "MODEL_DIVERGENCE"
    OBSERVATION = "OBSERVATION"
    MICROSTRUCTURE = "MICROSTRUCTURE"


@dataclass
class SignalInputs:
    """All data needed to compute any alpha signal.

    This is the universal input structure passed to every signal's compute()
    function. Not all signals use all fields — a microstructure signal
    only needs the orderbook, while a model divergence signal needs the
    calibrated forecast and grand ensemble PDF.

    Attributes:
        station: ICAO station code.
        market_ticker: Kalshi market ticker.
        market_price_yes: Current YES price in [0, 1].
        grand_ensemble_pdf: The 164-member grand ensemble (from ingestion).
        calibrated_forecast: EMOS-calibrated forecast distribution.
        metar_obs: Recent METAR observations (list of MetarObs).
        nws_forecast: NWS grid-point forecast.
        orderbook: Current Kalshi orderbook snapshot.
    """

    station: str = ""
    market_ticker: str = ""
    market_price_yes: float = 0.5
    grand_ensemble_pdf: object | None = None  # GrandEnsemblePDF
    calibrated_forecast: CalibratedForecast | None = None
    metar_obs: list | None = None
    nws_forecast: object | None = None  # NWSForecast
    orderbook: Orderbook | None = None
    forecast_timestamp: object | None = None  # datetime of last forecast refresh


@dataclass
class AlphaSignal:
    """A single discoverable edge signal.

    Each signal takes current market state as input and outputs an
    estimated edge in probability points (e.g., +0.07 means model thinks
    true prob is 7 percentage points above market price).

    Attributes:
        signal_id: Unique identifier for this signal.
        family: Which family this signal belongs to.
        description: Human-readable description of what this signal captures.
        compute: Function that takes SignalInputs and returns edge in [-1, 1].
        weight: Current weight (0.0 to 1.0). Reduced by decay monitor.
        is_active: Whether this signal is currently being used.
    """

    signal_id: str
    family: str  # "MODEL_DIVERGENCE" | "OBSERVATION" | "MICROSTRUCTURE"
    description: str
    compute: Callable[[SignalInputs], float]  # Returns edge estimate in [-1, 1]
    weight: float = 1.0  # Reduced by decay monitor
    is_active: bool = True


@dataclass
class CombinedEdge:
    """Output of the alpha registry's signal combination.

    Attributes:
        raw_edge: Probability points above/below market price.
            Positive = model thinks true prob is higher than market.
            Negative = model thinks true prob is lower than market.
        confidence: 0-1 score based on signal agreement.
            Higher when multiple signals point the same direction.
        dominant_signal: Which signal is driving the edge.
        signal_breakdown: Dict of signal_id -> individual edge contribution.
    """

    raw_edge: float = 0.0
    confidence: float = 0.0
    dominant_signal: str = ""
    signal_breakdown: dict[str, float] = field(default_factory=dict)


# --- Alpha Registry ---


class AlphaRegistry:
    """Central registry for all alpha signals.

    Manages signal registration, activation/deactivation, and the
    combination of multiple signals into a single edge estimate.

    The registry is the bridge between signal discovery (miner) and
    signal usage (orchestrator). Signals are registered here, weighted
    by the decay monitor, and combined for the Kelly sizer.

    Uses shared class-level state so all AlphaRegistry instances share
    the same signal store. This allows signal modules to register via
    a local AlphaRegistry() and have the orchestrator see them.
    """

    _shared_signals: ClassVar[dict[str, AlphaSignal]] = {}
    _shared_ic_scores: ClassVar[dict[str, float]] = {}

    def __init__(self):
        self._signals = AlphaRegistry._shared_signals
        self._ic_scores = AlphaRegistry._shared_ic_scores

    def register(self, signal: AlphaSignal) -> None:
        """Register a new alpha signal.

        Args:
            signal: The AlphaSignal to register.
        """
        self._signals[signal.signal_id] = signal
        logger.info(
            f"Registered signal: {signal.signal_id} "
            f"(family={signal.family}, weight={signal.weight:.2f})"
        )

    def get_active_signals(self) -> list[AlphaSignal]:
        """Return all active signals, sorted by weight (highest first)."""
        active = [s for s in self._signals.values() if s.is_active and s.weight > 0]
        return sorted(active, key=lambda s: s.weight, reverse=True)

    def compute_combined_edge(
        self,
        inputs: SignalInputs,
    ) -> CombinedEdge:
        """Combine all active signals into a single probability estimate.

        Method: weighted average of individual signal edges, where weights
        are the product of each signal's current IC and its registry weight.

        The combination formula is:
            combined_edge = sum(w_i * edge_i) / sum(w_i)
        where w_i = signal.weight * IC_i (or just signal.weight if IC unavailable)

        Confidence is computed as the fraction of signals that agree on direction,
        weighted by their contribution to the combined edge.

        Args:
            inputs: SignalInputs with all market/forecast data.

        Returns:
            CombinedEdge with the combined edge, confidence, and breakdown.
        """
        active_signals = self.get_active_signals()

        if not active_signals:
            return CombinedEdge(raw_edge=0.0, confidence=0.0, dominant_signal="none")

        edges = {}
        weights = {}

        for signal in active_signals:
            try:
                edge = signal.compute(inputs)
                # Clamp to [-1, 1]
                edge = max(-1.0, min(1.0, edge))
                edges[signal.signal_id] = edge

                # Weight = registry weight * IC (if available)
                ic = self._ic_scores.get(signal.signal_id, 1.0)
                weights[signal.signal_id] = signal.weight * max(ic, 0.0)

            except Exception as e:
                logger.warning(f"Signal {signal.signal_id} computation failed: {e}")
                continue

        if not edges:
            return CombinedEdge(raw_edge=0.0, confidence=0.0, dominant_signal="none")

        # Weighted average
        total_weight = sum(weights.values())
        if total_weight <= 0:
            return CombinedEdge(raw_edge=0.0, confidence=0.0, dominant_signal="none")

        combined_edge = sum(
            edges[sid] * weights[sid] for sid in edges
        ) / total_weight

        # Signal breakdown (each signal's weighted contribution)
        breakdown = {
            sid: edges[sid] * weights[sid] / total_weight
            for sid in edges
        }

        # Confidence: agreement among signals
        # High confidence when signals point the same direction
        if combined_edge != 0:
            agreement_sum = sum(
                weights[sid]
                for sid in edges
                if (edges[sid] > 0) == (combined_edge > 0)
            )
            confidence = agreement_sum / total_weight
        else:
            confidence = 0.0

        # Dominant signal: the one contributing the most to the combined edge
        dominant = max(breakdown, key=lambda k: abs(breakdown[k]))

        return CombinedEdge(
            raw_edge=float(combined_edge),
            confidence=float(confidence),
            dominant_signal=dominant,
            signal_breakdown=breakdown,
        )

    def set_ic(self, signal_id: str, ic: float) -> None:
        """Update the IC score for a signal (used by decay monitor)."""
        self._ic_scores[signal_id] = ic

    def save_state(self, path: str | Path | None = None) -> None:
        """Persist registry weights to data/alpha_store/."""
        if path is None:
            path = Path(__file__).resolve().parent.parent.parent / "data" / "alpha_store"
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        state = {
            "signals": {},
            "ic_scores": self._ic_scores,
            "saved_at": datetime.utcnow().isoformat(),
        }
        for sid, signal in self._signals.items():
            state["signals"][sid] = {
                "signal_id": signal.signal_id,
                "family": signal.family,
                "description": signal.description,
                "weight": signal.weight,
                "is_active": signal.is_active,
            }

        with open(path / "registry_state.json", "w") as f:
            json.dump(state, f, indent=2)
        logger.debug(f"Saved alpha registry state to {path}")

    def load_state(self, path: str | Path | None = None) -> None:
        """Load registry weights from data/alpha_store/.

        Note: This only restores weights and IC scores, not the compute functions.
        Compute functions must be re-registered at startup.
        """
        if path is None:
            path = Path(__file__).resolve().parent.parent.parent / "data" / "alpha_store"
        path = Path(path)

        state_file = path / "registry_state.json"
        if not state_file.exists():
            logger.info("No saved alpha registry state found")
            return

        with open(state_file) as f:
            state = json.load(f)

        # Update shared IC scores in-place (don't rebind the reference)
        loaded_ic = state.get("ic_scores", {})
        self._ic_scores.clear()
        self._ic_scores.update(loaded_ic)

        # Update weights for already-registered signals
        for sid, saved in state.get("signals", {}).items():
            if sid in self._signals:
                self._signals[sid].weight = saved.get("weight", 1.0)
                self._signals[sid].is_active = saved.get("is_active", True)

        logger.info(f"Loaded alpha registry state: {len(state.get('signals', {}))} signals")

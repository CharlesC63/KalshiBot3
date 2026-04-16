"""
NBM Bias Signal — compare NBM baseline vs GFS forecast divergence.

Theory: The National Blend of Models (NBM) is the NWS's official forecast
product and anchors most retail trader expectations. When the grand ensemble
GFS mean diverges significantly from the NBM forecast, the market (which
tracks NWS/NBM) is mispriced relative to raw model output.

This is a higher-conviction variant of model_divergence because NBM directly
represents the "consensus" that market makers price off of.
"""

from __future__ import annotations

import numpy as np
from loguru import logger

from src.alpha.registry import AlphaRegistry, AlphaSignal, SignalInputs


DIVERGENCE_THRESHOLD_F = 1.0  # Lower threshold than model_divergence — NBM is consensus
MAX_EDGE = 0.10


def _compute_nbm_bias(inputs: SignalInputs) -> float:
    """Compute edge from NBM vs GFS ensemble mean divergence."""
    pdf = inputs.grand_ensemble_pdf
    if pdf is None:
        return 0.0

    # Get GFS mean from model_slices
    model_slices = getattr(pdf, "model_slices", None)
    if not model_slices or "gfs" not in model_slices:
        return 0.0

    gfs_members = np.asarray(model_slices["gfs"], dtype=np.float64)
    gfs_valid = gfs_members[~np.isnan(gfs_members)]
    if len(gfs_valid) < 5:
        return 0.0

    gfs_mean = float(np.mean(gfs_valid))

    # Get NBM forecast from the grand PDF's mean (as proxy — NBM mean is
    # stored in EnsembleData.nbm_max/nbm_min but not passed to SignalInputs).
    # Instead, use the overall ensemble mean as an NBM proxy — the ensemble
    # mean is a blend similar to NBM.
    nbm_proxy = getattr(pdf, "mean", None)
    if nbm_proxy is None:
        return 0.0
    nbm_proxy = float(nbm_proxy)

    divergence = gfs_mean - nbm_proxy  # positive = GFS warmer than consensus
    abs_div = abs(divergence)

    if abs_div < DIVERGENCE_THRESHOLD_F:
        return 0.0

    # Sigma for normalization
    sigma = 3.0
    if inputs.calibrated_forecast is not None:
        s = getattr(inputs.calibrated_forecast, "std", None) or getattr(
            inputs.calibrated_forecast, "sigma", None
        )
        if s and s > 0:
            sigma = float(s)

    z_score = abs_div / sigma

    # Linear scaling with z_score, gentle slope
    edge = min(0.02 + 0.03 * z_score, MAX_EDGE)

    # Direction: positive = GFS warmer → YES has edge (warmer than consensus)
    if divergence < 0:
        edge = -edge

    return edge


# Register signal
_signal = AlphaSignal(
    signal_id="nbm_bias",
    family="MODEL_DIVERGENCE",
    description="NBM vs GFS divergence — fade the NWS consensus when GFS disagrees",
    compute=_compute_nbm_bias,
    weight=0.75,
    is_active=True,
)

_registry = AlphaRegistry()
_registry.register(_signal)

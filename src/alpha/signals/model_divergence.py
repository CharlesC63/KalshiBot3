"""
GFS vs ECMWF Divergence Signal.

Theory: When GFS and ECMWF ensemble means disagree by >1.5°F, the market
(anchored to the NWS blend of both) systematically misprices the tails.
Edge = f(divergence magnitude / EMOS sigma), with sigmoid mapping.

The 164-member grand ensemble is structured:
  - indices 0:31  = GFS (31 members)
  - indices 31:82 = ECMWF IFS (51 members)
  - indices 82:133 = ECMWF AIFS (51 members)
  - (remaining = AI-GFS if present)
"""

from __future__ import annotations

import math

import numpy as np
from loguru import logger

from src.alpha.registry import AlphaRegistry, AlphaSignal, SignalInputs


DIVERGENCE_THRESHOLD_F = 1.5  # minimum °F to trigger
SIGMOID_SCALE = 2.5
SIGMOID_OFFSET = 0.7
MAX_EDGE = 0.15


def _compute_gfs_ecmwf_divergence(inputs: SignalInputs) -> float:
    """Compute edge from GFS vs ECMWF ensemble mean divergence."""
    pdf = inputs.grand_ensemble_pdf
    if pdf is None:
        return 0.0

    # Prefer named model_slices (reliable regardless of DataFrame ordering)
    model_slices = getattr(pdf, "model_slices", None)
    if model_slices and "gfs" in model_slices and ("ifs" in model_slices or "aifs" in model_slices):
        gfs_members = np.asarray(model_slices["gfs"], dtype=np.float64)
        # Combine IFS and AIFS as "ECMWF" members
        ecmwf_parts = []
        if "ifs" in model_slices:
            ecmwf_parts.append(np.asarray(model_slices["ifs"], dtype=np.float64))
        if "aifs" in model_slices:
            ecmwf_parts.append(np.asarray(model_slices["aifs"], dtype=np.float64))
        ecmwf_members = np.concatenate(ecmwf_parts)
    else:
        # Fallback: use hard-coded indices (legacy path)
        members = getattr(pdf, "member_values", None)
        if members is None or len(members) < 82:
            return 0.0
        members = np.asarray(members, dtype=np.float64)
        gfs_members = members[:31]
        ecmwf_members = members[31:82]

    gfs_valid = gfs_members[~np.isnan(gfs_members)]
    ecmwf_valid = ecmwf_members[~np.isnan(ecmwf_members)]

    if len(gfs_valid) < 5 or len(ecmwf_valid) < 5:
        return 0.0

    gfs_mean = float(np.mean(gfs_valid))
    ecmwf_mean = float(np.mean(ecmwf_valid))
    divergence = ecmwf_mean - gfs_mean  # positive = ECMWF warmer
    abs_div = abs(divergence)

    if abs_div < DIVERGENCE_THRESHOLD_F:
        return 0.0

    # EMOS forecast sigma for normalization
    sigma = 3.0
    if inputs.calibrated_forecast is not None:
        s = getattr(inputs.calibrated_forecast, "std", None) or getattr(
            inputs.calibrated_forecast, "sigma", None
        )
        if s and s > 0:
            sigma = float(s)

    z_score = abs_div / sigma

    # Sigmoid mapping: z=0.5→~0.04, z=1.0→~0.07, z=2.0→~0.10
    raw_edge = 0.12 / (1.0 + math.exp(-SIGMOID_SCALE * (z_score - SIGMOID_OFFSET)))
    edge = min(raw_edge, MAX_EDGE)

    # Direction: positive edge = YES side has edge (ECMWF warmer → higher temp likely)
    if divergence < 0:
        edge = -edge

    return edge


# Register signal
_signal = AlphaSignal(
    signal_id="gfs_ecmwf_divergence",
    family="MODEL_DIVERGENCE",
    description="GFS vs ECMWF ensemble mean divergence — fade the NWS blend",
    compute=_compute_gfs_ecmwf_divergence,
    weight=1.0,
    is_active=True,
)

_registry = AlphaRegistry()
_registry.register(_signal)

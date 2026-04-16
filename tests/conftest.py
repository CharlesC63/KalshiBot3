"""
Shared pytest fixtures for KalshiBot 3.0 tests.
"""

from __future__ import annotations

import pytest
import numpy as np


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded random generator for reproducible tests."""
    return np.random.default_rng(42)


@pytest.fixture
def sample_ensemble_data(rng: np.random.Generator) -> dict:
    """Synthetic ensemble forecast data for testing.

    Returns dict with keys matching the 4 model groups:
      gfs_members (31,), aigefs_members (31,),
      ifs_members (51,), aifs_members (51,)
    All values in Fahrenheit, centered around 75°F.
    """
    return {
        "gfs_members": rng.normal(75.0, 3.0, size=31),
        "aigefs_members": rng.normal(75.0, 3.0, size=31),
        "ifs_members": rng.normal(75.5, 2.8, size=51),
        "aifs_members": rng.normal(74.8, 3.2, size=51),
    }


@pytest.fixture
def sample_emos_training_data(rng: np.random.Generator) -> dict:
    """30 days of ensemble means, stds, and verifying observations for EMOS fitting."""
    n = 30
    true_temps = rng.normal(72.0, 8.0, size=n)
    ensemble_means = true_temps + rng.normal(1.0, 1.5, size=n)  # slight warm bias
    ensemble_stds = rng.uniform(2.0, 5.0, size=n)
    return {
        "ensemble_means": ensemble_means,
        "ensemble_stds": ensemble_stds,
        "observations": true_temps,
    }

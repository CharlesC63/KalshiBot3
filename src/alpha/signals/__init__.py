"""
Alpha signal implementations — auto-register on import.

Importing this package triggers side-effect registration of all signals
into the AlphaRegistry singleton.
"""

from src.alpha.signals import model_divergence  # noqa: F401
from src.alpha.signals import observation  # noqa: F401
from src.alpha.signals import microstructure  # noqa: F401

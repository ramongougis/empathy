"""Empathy: One-line conceptual empathy & multi-domain steering wrapper for open-weight LLMs (powered by sublock v2)."""
from .api import EmpathyModel, PRESETS, empathy

__version__ = "0.1.0"
__all__ = ["empathy", "EmpathyModel", "PRESETS", "__version__"]

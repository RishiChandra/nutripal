"""Nutri Pal - photo->macro subagent."""
from __future__ import annotations

from .analyze import MealAnalysis, analyze_meal

__version__ = "0.0.1"

__all__ = ["analyze_meal", "MealAnalysis", "__version__"]

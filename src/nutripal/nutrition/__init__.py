"""Deterministic nutrition layer (Phase 1).

Turns the model's ``db_query`` + grams into real macros via a nutrition DB and pure arithmetic:
``resolve_food`` (DB lookup, cache-first) -> ``scale_item`` (densities x grams) -> ``aggregate``
(totals, calorie band, swing). ``build_meal_report`` runs the whole thing over a ``Pass2Output``
and produces the ``MealReport`` the Pass-3 gate consumes.

No macro number ever comes from the model; it all originates here.
"""
from __future__ import annotations

from .cache import ResolutionCache
from .client import NUTRIENT_NUMBERS, USDAFoodDataCentral
from .compute import aggregate, scale_item
from .matching import match_score
from .pipeline import build_meal_report, default_db_and_cache, enrich_estimate
from .resolve import NO_MATCH_DESCRIPTION, resolve_food
from .types import Cache, FoodHit, NutritionDB, ResolvedFood

__all__ = [
    # interfaces + DTOs
    "NutritionDB",
    "Cache",
    "FoodHit",
    "ResolvedFood",
    # resolve
    "resolve_food",
    "NO_MATCH_DESCRIPTION",
    "match_score",
    # compute
    "scale_item",
    "aggregate",
    # pipeline
    "enrich_estimate",
    "build_meal_report",
    "default_db_and_cache",
    # back ends
    "USDAFoodDataCentral",
    "NUTRIENT_NUMBERS",
    "ResolutionCache",
]

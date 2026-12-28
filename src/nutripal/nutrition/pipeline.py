"""The deterministic layer's two touchpoints.

- :func:`enrich_estimate` (after Pass 1): attaches each item's database match to the visual
  estimate, so Pass 2 can see when a note or a reply shows the match is the wrong food.
- :func:`build_meal_report` (after Pass 2): ``Pass2Output`` -> ``MealReport``, the gate's input.
  Resolves every reconciled item and every note-added item against the nutrition DB, scales
  each by its portion range, and aggregates. Items added from notes get a synthetic id and
  ``source="notes"``; everything carried from the photo is ``source="photo"``.

Both resolve through the same cache, so an item Pass 2 leaves alone costs one lookup.
"""
from __future__ import annotations

from typing import Any

from nutripal.config import get_settings
from nutripal.schemas import MealReport, Pass1Output, Pass2Output

from .cache import ResolutionCache
from .client import USDAFoodDataCentral
from .compute import aggregate, scale_item
from .resolve import resolve_food
from .types import Cache, NutritionDB, ResolvedFood


def _resolve(item: object, db: NutritionDB, cache: Cache | None) -> ResolvedFood:
    # Pass1Item, Pass2Item and AddedItem all expose ``db_query``, ``state`` and ``brand``.
    return resolve_food(
        item.db_query,
        getattr(item, "state", None),
        brand=getattr(item, "brand", None),
        db=db,
        cache=cache,
    )


def enrich_estimate(
    pass1: Pass1Output, *, db: NutritionDB, cache: Cache | None = None
) -> dict[str, Any]:
    """Pass 1's estimate as JSON-ready data, each item with the ``db_match`` its query found.

    The match shows the entry's description, ``match_confidence`` and calories per 100 g
    (rounded: this is an output edge). It is for Pass 2 to read, never to compute with: the
    report is built from Pass 2's own ``db_query`` afterwards.
    """
    estimate = pass1.model_dump(mode="json")
    for item, data in zip(pass1.items, estimate["items"], strict=True):
        resolved = _resolve(item, db, cache)
        match = resolved.db_match
        data["db_match"] = {
            "description": match.description,
            "match_confidence": match.match_confidence,
            "kcal_per_100g": round(resolved.kcal_per_g * 100) if resolved.per_g else None,
        }
        if match.brand:
            data["db_match"]["brand"] = match.brand
    return estimate


def build_meal_report(
    pass2: Pass2Output,
    *,
    db: NutritionDB,
    cache: Cache | None = None,
    swing_mode: str | None = None,
) -> MealReport:
    """Run the full deterministic layer over a reconciled (Pass 2) meal."""
    scaled = []

    for item in pass2.items:
        scaled.append(
            scale_item(
                id=item.id,
                name=item.name,
                portion=item.portion,
                resolved=_resolve(item, db, cache),
                recognition_confidence=item.recognition_confidence,
                source="photo",
            )
        )

    for index, added in enumerate(pass2.added_from_notes, start=1):
        scaled.append(
            scale_item(
                id=added.id or f"added_{index}",
                name=added.name,
                portion=added.portion,
                resolved=_resolve(added, db, cache),
                recognition_confidence=added.recognition_confidence,
                source="notes",
            )
        )

    return aggregate(scaled, swing_mode=swing_mode)


def default_db_and_cache() -> tuple[NutritionDB, ResolutionCache]:
    """Build the production DB + cache from :class:`Settings`. Requires ``USDA_FDC_API_KEY``."""
    settings = get_settings()
    if not settings.usda_fdc_api_key:
        raise RuntimeError(
            "USDA_FDC_API_KEY is not set; add it to .env to query USDA FoodData Central."
        )
    return USDAFoodDataCentral(settings.usda_fdc_api_key), ResolutionCache(settings.cache_path)

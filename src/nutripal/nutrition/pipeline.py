"""Top-level deterministic pass: ``Pass2Output`` -> ``MealReport`` (the Pass-3 gate's input).

Resolves every reconciled item and every note-added item against the nutrition DB, scales each
by its portion range, and aggregates. Items added from notes get a synthetic id and
``source="notes"``; everything carried from the photo is ``source="photo"``.
"""
from __future__ import annotations

from nutripal.config import get_settings
from nutripal.schemas import MealReport, Pass2Output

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

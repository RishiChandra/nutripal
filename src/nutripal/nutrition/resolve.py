"""Touchpoint 1: resolve a ``db_query`` + ``state`` to a nutrition-DB entry, cache-first.

``resolve_food`` does no arithmetic beyond the per-100g -> per-gram conversion; all portion
scaling happens later in :mod:`nutripal.nutrition.compute`. A miss (no DB hit) returns an
empty-density ``ResolvedFood`` with ``match_confidence`` 0.0 rather than raising: downstream
math then yields zero calories for the item, and the 0.0 match lets the gate raise an
identity question instead of silently swallowing the food. Misses are cached too, so looking an
item up before Pass 2 and again after it costs one search.
"""
from __future__ import annotations

from nutripal.schemas import DbMatch

from .types import Cache, NutritionDB, ResolvedFood

NO_MATCH_DESCRIPTION = "no database match"


def resolve_food(
    db_query: str,
    state: str | None = None,
    *,
    brand: str | None = None,
    db: NutritionDB,
    cache: Cache | None = None,
) -> ResolvedFood:
    """Look up one food, converting the DB's per-100g nutrients to per-gram densities.

    The cache is keyed on the raw ``(db_query, state, brand)`` so it is DB-agnostic; the back
    end decides how to fold ``state`` (preparation) and ``brand`` into its own search.
    """
    brand = (brand or "").strip() or None
    if cache is not None:
        cached = cache.get(db_query, state, brand)
        if cached is not None:
            return cached

    hit = db.search(db_query, prep=state, brand=brand)
    if hit is None:
        resolved = ResolvedFood(
            db_match=DbMatch(fdc_id=None, description=NO_MATCH_DESCRIPTION, match_confidence=0.0),
            per_g={},
        )
    else:
        resolved = ResolvedFood(
            db_match=DbMatch(
                fdc_id=hit.fdc_id,
                description=hit.description,
                match_confidence=hit.score,
                data_type=hit.data_type,
                brand=hit.brand,
            ),
            per_g={key: value / 100.0 for key, value in hit.per_100g.items()},
        )
    if cache is not None:
        cache.set(db_query, state, resolved, brand)
    return resolved

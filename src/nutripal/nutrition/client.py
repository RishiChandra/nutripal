"""USDA FoodData Central client (free API), implementing the ``NutritionDB`` protocol.

FDC is the primary source for whole/prepared foods. Branded and restaurant items (Nutritionix,
Edamam) are out of scope for Phase 1 - add them later as additional ``NutritionDB``
implementations behind the same seam.

FDC nutrients are per 100 g. We keep the five macros the pipeline totals (kcal, protein, carb,
fat, fiber); the schema is extensible if more are wanted. FDC search exposes no reliable 0-1
relevance field, so ``match_confidence`` is a deterministic string similarity between the query
and the returned description - enough to let a weak match trip the Pass-3 identity gate.
"""
from __future__ import annotations

from difflib import SequenceMatcher

import httpx

from .types import FoodHit

FDC_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"

# USDA nutrient numbers -> our macro keys.
NUTRIENT_NUMBERS = {
    "208": "kcal",     # Energy
    "203": "protein",  # Protein
    "205": "carb",     # Carbohydrate, by difference
    "204": "fat",      # Total lipid (fat)
    "291": "fiber",    # Fiber, total dietary
}
DEFAULT_DATA_TYPES = ["Foundation", "SR Legacy"]


def _match_score(query: str, description: str) -> float:
    """Deterministic 0-1 similarity; 1.0 for an exact (case-insensitive) description match."""
    return round(SequenceMatcher(None, query.lower(), description.lower()).ratio(), 3)


class USDAFoodDataCentral:
    """Minimal FoodData Central search client. Returns the single top result as a ``FoodHit``."""

    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        timeout: float = 10.0,
        data_types: list[str] | None = None,
        page_size: int = 5,
    ) -> None:
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._data_types = data_types or list(DEFAULT_DATA_TYPES)
        self._page_size = page_size

    def search(self, query: str, *, prep: str | None = None) -> FoodHit | None:
        full_query = f"{query} {prep}".strip() if prep else query
        response = self._client.get(
            FDC_SEARCH_URL,
            params={
                "query": full_query,
                "api_key": self._api_key,
                "pageSize": self._page_size,
                "dataType": self._data_types,
            },
        )
        response.raise_for_status()
        foods = response.json().get("foods", [])
        if not foods:
            return None

        food = foods[0]
        per_100g: dict[str, float] = {}
        for nutrient in food.get("foodNutrients", []):
            key = NUTRIENT_NUMBERS.get(str(nutrient.get("nutrientNumber", "")))
            value = nutrient.get("value")
            if key is not None and value is not None:
                per_100g[key] = float(value)

        description = food.get("description", "")
        return FoodHit(
            fdc_id=food.get("fdcId"),
            description=description,
            per_100g=per_100g,
            score=_match_score(full_query, description),
        )

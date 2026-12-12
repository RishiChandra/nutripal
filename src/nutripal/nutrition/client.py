"""USDA FoodData Central client (free API), implementing the ``NutritionDB`` protocol.

FDC is the primary source for whole and prepared foods. Branded and restaurant items
(Nutritionix, Edamam) are out of scope - add them later as more ``NutritionDB``
implementations behind the same seam.

FDC's own result order is only a starting pool. Each search fetches up to ``page_size``
candidates from the generic data types (Foundation, SR Legacy, and FNDDS - the survey database
of foods as eaten), scores every one against the ``db_query`` and the item's preparation with
:func:`nutripal.nutrition.matching.relevance`, and returns the best. Its clamped 0-1 score
becomes ``match_confidence``. Candidates without a usable calorie value are skipped: a hit
without kcal would silently count as zero calories.

FDC nutrients are per 100 g. We keep the five macros the pipeline totals (kcal, protein, carb,
fat, fiber). The API key travels in the ``X-Api-Key`` header, never in the URL, so it can't
leak into logs or error messages.
"""
from __future__ import annotations

from typing import Any

import httpx

from .matching import relevance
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
# Foundation foods often give energy only as Atwater values, or (in search results) not at all.
# Without "208", try these in order, then 4/4/9 kcal per gram of protein/carb/fat.
ENERGY_FALLBACKS = ("958", "957")  # Energy (Atwater Specific Factors), (Atwater General Factors)
DEFAULT_DATA_TYPES = ["Foundation", "SR Legacy", "Survey (FNDDS)"]
DEFAULT_PAGE_SIZE = 50


def per_100g(food: dict[str, Any]) -> dict[str, float]:
    """Macros per 100 g from one FDC search result. No ``"kcal"`` key if energy is unknown."""
    values: dict[str, float] = {}
    for nutrient in food.get("foodNutrients", []):
        value = nutrient.get("value")
        if value is not None:
            values[str(nutrient.get("nutrientNumber", ""))] = float(value)
    macros = {key: values[number] for number, key in NUTRIENT_NUMBERS.items() if number in values}
    if "kcal" not in macros:
        energy = next((values[number] for number in ENERGY_FALLBACKS if number in values), None)
        if energy is None and {"protein", "carb", "fat"} <= macros.keys():
            energy = 4 * macros["protein"] + 4 * macros["carb"] + 9 * macros["fat"]
        if energy is not None:
            macros["kcal"] = energy
    return macros


class USDAFoodDataCentral:
    """FoodData Central search client: ranks the candidates and returns the best ``FoodHit``."""

    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        timeout: float = 10.0,
        data_types: list[str] | None = None,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> None:
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._data_types = data_types or list(DEFAULT_DATA_TYPES)
        self._page_size = page_size

    def search(self, query: str, *, prep: str | None = None) -> FoodHit | None:
        """Best entry for ``query``; ``prep`` (the item's state) only steers the ranking."""
        response = self._client.post(
            FDC_SEARCH_URL,
            headers={"X-Api-Key": self._api_key},
            json={"query": query, "dataType": self._data_types, "pageSize": self._page_size},
        )
        response.raise_for_status()

        best: tuple[float, dict[str, Any], dict[str, float]] | None = None
        for food in response.json().get("foods", []):
            macros = per_100g(food)
            if "kcal" not in macros:
                continue
            score = relevance(
                query,
                food.get("description", ""),
                prep=prep,
                common_names=food.get("commonNames") or "",
                additional_descriptions=food.get("additionalDescriptions") or "",
            )
            if best is None or score > best[0]:  # strict: ties keep FDC's order
                best = (score, food, macros)
        if best is None or best[0] <= 0:
            return None

        score, food, macros = best
        return FoodHit(
            fdc_id=food.get("fdcId"),
            description=food.get("description", ""),
            per_100g=macros,
            score=round(min(1.0, score), 3),
        )

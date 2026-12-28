"""USDA FoodData Central client (free API), implementing the ``NutritionDB`` protocol.

FDC is the source for whole and prepared foods, and for packaged foods whose brand Pass 1 read
off the package. Restaurant items (Nutritionix, Edamam) are out of scope - add them later as
more ``NutritionDB`` implementations behind the same seam.

FDC's own result order is only a starting pool. Each search fetches up to ``page_size``
candidates, scores every one against the ``db_query`` and the item's preparation with
:func:`nutripal.nutrition.matching.relevance`, and returns the best. Its clamped 0-1 score
becomes ``match_confidence``. Candidates without a usable calorie value are skipped: a hit
without kcal would silently count as zero calories.

- Generic search (every item): the generic data types - Foundation, SR Legacy, and FNDDS, the
  survey database of foods as eaten. Two rules look at all the results at once: entries that
  don't name the query's food up front, and special versions nobody asked for (a chain's own
  dish, baby food), are cut, but only when some other entry in the results passes that test.
- Branded search (only items with a ``brand``): FDC's Branded data, products as labeled. Only
  products of that brand compete. Their names are terse ("COCA-COLA, COLA"), so a USDA-style
  query ("soft drink, cola") may cover them only in part; when no product scores at least
  ``MIN_BRANDED_SCORE``, the generic search runs too and the better of the two wins.

FDC nutrients are per 100 g; branded drinks are per 100 ml, which this treats as 100 g (a few
percent high for soda, more for syrups). We keep the five macros the pipeline totals (kcal,
protein, carb, fat, fiber). The API key travels in the ``X-Api-Key`` header, never in the URL,
so it can't leak into logs or error messages.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from .matching import (
    FIRST_WORD_MISMATCH,
    SPECIAL_VERSION,
    leading_food,
    names_food_first,
    relevance,
    special_version,
)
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
BRANDED_DATA_TYPES = ["Branded"]
DEFAULT_PAGE_SIZE = 50
MIN_BRANDED_SCORE = 0.5  # below this, the generic entry may name the food better
# FDC sometimes answers 503 for a moment. Try again after these pauses (seconds); 429 and other
# 5xx answers and dropped connections too. Anything else (400, a bad key) fails at once.
RETRY_DELAYS = (1.0, 3.0, 9.0)

_POSSESSIVE = re.compile(r"['\u2019]s\b", re.IGNORECASE)
_NOT_ALNUM = re.compile(r"[^a-z0-9]+")


def _compact(text: str | None) -> str:
    """Lowercase letters and digits only: "Coca-Cola" -> "cocacola", "M&M's" -> "mm"."""
    return _NOT_ALNUM.sub("", _POSSESSIVE.sub("", (text or "").lower()))


def is_brand(food: dict[str, Any], brand: str) -> bool:
    """Is this branded product made by ``brand``? Its owner, brand name or description must
    contain the brand, ignoring case, spacing, punctuation and a possessive "'s"."""
    wanted = _compact(brand)
    if not wanted:
        return False
    fields = (food.get("brandOwner"), food.get("brandName"), food.get("description"))
    return any(wanted in _compact(field) for field in fields)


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
        retry_delays: tuple[float, ...] = RETRY_DELAYS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._data_types = data_types or list(DEFAULT_DATA_TYPES)
        self._page_size = page_size
        self._retry_delays = retry_delays
        self._sleep = sleep

    def search(
        self, query: str, *, prep: str | None = None, brand: str | None = None
    ) -> FoodHit | None:
        """Best entry for ``query``; ``prep`` (the item's state) only steers the ranking.

        With a ``brand``, that brand's products are searched first; see the module docstring.
        """
        if not brand:
            return self._generic(query, prep)
        branded = self._branded(query, prep, brand)
        if branded is not None and branded.score >= MIN_BRANDED_SCORE:
            return branded
        generic = self._generic(query, prep, brand)  # SR Legacy lists some chains' own dishes
        if branded is None or (generic is not None and generic.score >= branded.score):
            return generic
        return branded

    def _generic(self, query: str, prep: str | None, brand: str | None = None) -> FoodHit | None:
        foods = [food for food in self._fetch(query, self._data_types) if "kcal" in per_100g(food)]
        # The first-word rule (see matching): cut entries that don't name the query's food up
        # front, unless none of the results does - then the query's first word isn't how USDA
        # names this food, and the rule has nothing to go on.
        lead = leading_food(query)
        misnamed: set[int] = set()
        if lead is not None:
            names = [
                names_food_first(
                    food.get("description", ""),
                    lead,
                    common_names=food.get("commonNames") or "",
                    additional_descriptions=food.get("additionalDescriptions") or "",
                )
                for food in foods
            ]
            if any(names):
                misnamed = {id(food) for food, named in zip(foods, names, strict=True) if not named}
        # A chain's own dish or baby food that nobody asked for is cut, unless every result is
        # one: then there is no plain entry to prefer.
        specials = [special_version(query, f.get("description", ""), brand=brand) for f in foods]
        special: set[int] = set()
        if not all(specials):
            special = {id(food) for food, odd in zip(foods, specials, strict=True) if odd}

        def score(food: dict[str, Any]) -> float:
            value = relevance(
                query,
                food.get("description", ""),
                prep=prep,
                brand=brand,
                common_names=food.get("commonNames") or "",
                additional_descriptions=food.get("additionalDescriptions") or "",
            )
            if id(food) in misnamed:
                value *= FIRST_WORD_MISMATCH
            if id(food) in special:
                value *= SPECIAL_VERSION
            return value

        return self._best(foods, score)

    def _branded(self, query: str, prep: str | None, brand: str) -> FoodHit | None:
        foods = [food for food in self._fetch(f"{brand} {query}", BRANDED_DATA_TYPES)
                 if is_brand(food, brand)]
        # Every candidate is the asked-for brand, so no brand words count against it: neither
        # the brand read off the package nor the product's own owner and brand name ("GENERAL
        # MILLS, CHEERIOS, OAT CEREAL"). Lowercased, because branded names are often all
        # capitals, which the matcher would otherwise read as brand names nobody asked for.
        def score(food: dict[str, Any]) -> float:
            brands = " ".join(filter(None, (brand, food.get("brandOwner"), food.get("brandName"))))
            return relevance(query, food.get("description", "").lower(), prep=prep, brand=brands)

        return self._best(foods, score)

    def _fetch(self, query: str, data_types: list[str]) -> list[dict[str, Any]]:
        body = {"query": query, "dataType": data_types, "pageSize": self._page_size}
        for delay in (*self._retry_delays, None):
            try:
                response = self._client.post(
                    FDC_SEARCH_URL, headers={"X-Api-Key": self._api_key}, json=body
                )
            except httpx.TransportError:
                if delay is None:
                    raise
            else:
                transient = response.status_code == 429 or response.status_code >= 500
                if not transient or delay is None:
                    response.raise_for_status()
                    return response.json().get("foods", [])
            self._sleep(delay)
        raise AssertionError("unreachable")

    @staticmethod
    def _best(
        foods: list[dict[str, Any]], score_of: Callable[[dict[str, Any]], float]
    ) -> FoodHit | None:
        best: tuple[float, dict[str, Any], dict[str, float]] | None = None
        for food in foods:
            macros = per_100g(food)
            if "kcal" not in macros:
                continue
            score = score_of(food)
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
            data_type=food.get("dataType"),
            brand=food.get("brandName") or food.get("brandOwner") or None,
        )

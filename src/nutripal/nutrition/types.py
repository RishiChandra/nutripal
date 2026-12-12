"""Internal DTOs and interfaces for the deterministic nutrition layer.

``FoodHit`` is what a nutrition database returns (per-100g nutrients + a match score);
``ResolvedFood`` is that converted to per-gram densities plus the ``DbMatch`` handed downstream.
``NutritionDB`` and ``Cache`` are the seams the pipeline depends on, so tests (and future
branded-food back ends) can swap in their own implementations.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field

from nutripal.schemas import DbMatch, Macros


class FoodHit(BaseModel):
    """A single database result, nutrients expressed per 100 g (USDA reference basis)."""

    fdc_id: str | int | None = None
    description: str
    per_100g: Macros = Field(default_factory=dict)
    score: float = Field(ge=0, le=1, description="0-1 relevance of the query to this entry.")


class ResolvedFood(BaseModel):
    """A ``FoodHit`` as per-gram densities; cached and consumed by ``scale_item``."""

    db_match: DbMatch
    per_g: Macros = Field(default_factory=dict)

    @property
    def kcal_per_g(self) -> float:
        return self.per_g.get("kcal", 0.0)


@runtime_checkable
class NutritionDB(Protocol):
    """Anything that can turn a query (+ preparation) into a single best ``FoodHit``."""

    def search(self, query: str, *, prep: str | None = None) -> FoodHit | None: ...


@runtime_checkable
class Cache(Protocol):
    """Resolution cache keyed on ``(db_query, state)``."""

    def get(self, db_query: str, state: str | None) -> ResolvedFood | None: ...

    def set(self, db_query: str, state: str | None, resolved: ResolvedFood) -> None: ...

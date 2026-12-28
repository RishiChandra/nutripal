"""Deterministic-layer contracts: DB match, per-gram densities, scaled items, meal report.

All macro numbers and arithmetic live in code (never the model). ``per_g`` holds per-gram
densities; scaling multiplies by grams. This module also defines the report the gate decides on.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .pass1 import Portion

# Nutrient map keyed by name. Well-known keys: kcal, protein, carb, fat, fiber (extensible).
Macros = dict[str, float]


class DbMatch(BaseModel):
    fdc_id: str | int | None = None
    description: str
    match_confidence: float = Field(
        ge=0, le=1, description="How well db_query matched the DB entry."
    )
    data_type: str | None = Field(
        default=None, description="The entry's data set, e.g. 'SR Legacy' or 'Branded'."
    )
    brand: str | None = Field(default=None, description="A branded product's brand or owner.")


class ScaledItem(BaseModel):
    """One item after enrich + scale, carrying everything the Pass-3 gate needs.

    Design call-out: BOTH ``recognition_confidence`` and ``match_confidence`` are carried
    through, so the gate can raise an identity question from either a weak visual ID or a weak
    DB match (a bad match means ``kcal_per_g`` itself is wrong - which the portion range cannot
    capture). ``portion`` is the gram range the calories were scaled from; the questions about an
    item are phrased from it.
    """

    id: str
    name: str
    portion: Portion | None = Field(
        default=None, description="Final (Pass 2) grams and range behind the kcal figures."
    )
    db_match: DbMatch | None = None
    per_g: Macros = Field(default_factory=dict)
    macros: Macros = Field(default_factory=dict)
    macros_low: Macros = Field(default_factory=dict)
    macros_high: Macros = Field(default_factory=dict)
    kcal_point: float
    kcal_low: float
    kcal_high: float
    kcal_swing: float = Field(description="kcal_high - kcal_low; this item's calorie uncertainty.")
    macro_swings: Macros = Field(
        default_factory=dict,
        description="macros_high - macros_low for each nutrient: the same uncertainty in grams "
        "of protein, carb, fat and fiber, for users who track one of them.",
    )
    kcal_share: float | None = Field(
        default=None, description="Display-only share of total calories."
    )
    recognition_confidence: float = Field(ge=0, le=1)
    match_confidence: float | None = Field(default=None, ge=0, le=1)
    source: str = Field(default="photo", description="'photo' or 'notes' - item origin.")


class MealReport(BaseModel):
    """Aggregate report and the input document to the gate (``nutripal.gate.evaluate_gate``)."""

    items: list[ScaledItem]
    totals: Macros = Field(default_factory=dict)
    total_kcal_point: float
    total_kcal_swing: float
    swing_aggregation: Literal["linear", "quadrature"] = Field(
        default="linear",
        description="How total_kcal_swing combines the item swings: a sum, or root-sum-square.",
    )
    kcal_band: tuple[float, float] = Field(description="Asymmetric [low, high] calorie band.")
    total_macro_swings: Macros = Field(
        default_factory=dict,
        description="Each nutrient's item swings, combined like total_kcal_swing.",
    )

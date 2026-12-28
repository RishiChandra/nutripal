"""Pass 3 - Clarification gate (see docs/photo_subagent_prompts.md).

Impact is ``kcal_swing = (grams_high - grams_low) * kcal_per_g`` - portion uncertainty x
calorie density - NOT an item's share of the total. Two failure modes map to two question
types: PORTION (large swing) and IDENTITY (low recognition or weak DB match).

The ask-or-report decision is pure code (:func:`nutripal.gate.evaluate_gate`), driven by
:class:`GateThresholds`; it produces the whole :class:`GateOutput`. The model is called only when
there is something to ask, to phrase the chosen questions (:class:`Pass3Output`).
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from .nutrition import Macros

Mode = Literal["portion", "identity"]
Grams = Annotated[float, Field(ge=0)]

# For a user who tracks protein: 10 g of protein is about 30 g of chicken breast.
PROTEIN_ITEM_SWING_G = 10.0
PROTEIN_BAND_TOLERANCE_G = 20.0


class GateThresholds(BaseModel):
    """Defaults from CLAUDE.md conventions; tune against Nutrition5k."""

    band_tolerance_kcal: float = Field(
        default=120, ge=0, description="The meal's total_kcal_swing at or below this passes."
    )
    item_swing_kcal: float = Field(
        default=60, ge=0, description="An item with kcal_swing over this needs a portion question."
    )
    material_kcal: float = Field(
        default=40,
        ge=0,
        description="Items with kcal_high below this never get an identity question.",
    )
    id_threshold: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="recognition_confidence below this on a material photo item raises an "
        "identity question.",
    )
    match_threshold: float = Field(
        default=0.7,
        ge=0,
        le=1,
        description="match_confidence below this on a material item raises an identity question. "
        "Correct USDA matches score 0.8-1.0; partial ones such as 'Spaghetti sauce' for "
        "'spaghetti with marinara sauce' score about 0.67.",
    )
    max_questions: int = Field(default=2, ge=0, description="Questions asked per round, at most.")
    macro_item_swing: dict[str, Grams] = Field(
        default_factory=dict,
        description="Nutrients the user tracks besides calories, in grams: an item whose swing "
        "in one is over this needs a portion question, e.g. {'protein': 10}.",
    )
    macro_band_tolerance: dict[str, Grams] = Field(
        default_factory=dict,
        description="Nutrients the user tracks besides calories, in grams: the meal passes only "
        "if its total swing in each is at most this, e.g. {'protein': 20}.",
    )

    @classmethod
    def for_protein_tracking(cls, **overrides: Any) -> GateThresholds:
        """The defaults, plus protein: an item's protein swing over 10 g, or the meal's over
        20 g, needs a portion question, even when its calories alone wouldn't."""
        settings = {
            "macro_item_swing": {"protein": PROTEIN_ITEM_SWING_G},
            "macro_band_tolerance": {"protein": PROTEIN_BAND_TOLERANCE_G},
            **overrides,
        }
        return cls(**settings)

    def tracked_macros(self) -> list[str]:
        """The nutrients besides calories the gate keeps within tolerance, sorted."""
        return sorted(set(self.macro_item_swing) | set(self.macro_band_tolerance))


class Driver(BaseModel):
    item_id: str
    name: str
    mode: Mode
    kcal_point: float
    kcal_swing: float
    macro_swings: Macros = Field(
        default_factory=dict, description="The item's swing in each tracked nutrient (grams)."
    )
    reason: str


class Clarification(BaseModel):
    item_id: str
    type: Mode
    question: str
    removes_kcal_swing: float | None = Field(
        description="The item's kcal_swing, which a portion answer collapses. An identity answer "
        "fixes kcal_per_g instead, an error the swing doesn't measure. None when the item has no "
        "DB match, so its calories are unknown."
    )
    removes_macro_swings: Macros = Field(
        default_factory=dict,
        description="The item's swing in each tracked nutrient (grams), which a portion answer "
        "collapses too.",
    )


class GateOutput(BaseModel):
    gate: Literal["pass", "needs_clarification"]
    total_kcal_point: float
    total_kcal_swing: float
    total_macro_swings: Macros = Field(
        default_factory=dict, description="The meal's swing in each tracked nutrient (grams)."
    )
    finalize: bool = Field(
        description="True when nothing is left to ask: the meal passed, or every driver's "
        "question was already asked this meal."
    )
    drivers: list[Driver] = Field(default_factory=list)
    clarifications: list[Clarification] = Field(default_factory=list)
    notes_for_user_facing_report: str | None = None


class AskedQuestion(BaseModel):
    """A clarification as the user heard it: which item, which kind, in the words used."""

    item_id: str
    type: Mode
    question: str


class Exchange(BaseModel):
    """One reply from the user and the question(s) it answers. A spoken reply often covers
    every question of its round, so one reply may answer several."""

    asked: list[AskedQuestion]
    reply: str


class PhrasedQuestion(BaseModel):
    item_id: str
    question: str


class Pass3Output(BaseModel):
    """What the Pass-3 model returns: the wording for each question the code gate chose."""

    questions: list[PhrasedQuestion]

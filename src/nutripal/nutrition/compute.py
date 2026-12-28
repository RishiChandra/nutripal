"""Touchpoint 2: portion scaling and meal aggregation. Pure arithmetic, no I/O.

Every macro number in the system originates here (per-gram density x grams), never from the
model. Internally we keep full float precision; rounding happens once, at the outward edge,
when the ``MealReport`` is built - so per-item rounding never accumulates into the totals.

The impact metric the gate ranks on is ``kcal_swing = (grams_high - grams_low) * kcal_per_g`` -
portion uncertainty times calorie density - computed per item in ``scale_item``. The same
``range x density`` for every other nutrient is in ``macro_swings`` (grams), for users who track
protein or carbs; ``aggregate`` combines each the way it combines the calorie swings.
"""
from __future__ import annotations

from math import sqrt

from nutripal.config import get_settings
from nutripal.schemas import Macros, MealReport, Portion, ScaledItem

from .types import ResolvedFood

MACRO_ROUND = 1  # decimal places for macro grams / kcal at the output edge


def _scaled(per_g: Macros, grams: float) -> Macros:
    return {key: density * grams for key, density in per_g.items()}


def _round_macros(macros: Macros, ndigits: int = MACRO_ROUND) -> Macros:
    return {key: round(value, ndigits) for key, value in macros.items()}


def combine_swings(swings: list[float], swing_mode: str) -> float:
    """A meal's swing from its items': their sum (``"linear"``) or root-sum-square
    (``"quadrature"``)."""
    if swing_mode == "quadrature":
        return sqrt(sum(swing * swing for swing in swings))
    return sum(swings)


def scale_item(
    *,
    id: str,
    name: str,
    portion: Portion,
    resolved: ResolvedFood,
    recognition_confidence: float,
    source: str = "photo",
) -> ScaledItem:
    """Multiply per-gram densities by the point / low / high grams. Full precision retained.

    ``kcal_swing`` is derived from the calorie band, which is exactly ``(high - low) * kcal_per_g``.
    """
    per_g = resolved.per_g
    macros = _scaled(per_g, portion.grams)
    macros_low = _scaled(per_g, portion.grams_low)
    macros_high = _scaled(per_g, portion.grams_high)

    kcal_point = macros.get("kcal", 0.0)
    kcal_low = macros_low.get("kcal", 0.0)
    kcal_high = macros_high.get("kcal", 0.0)

    return ScaledItem(
        id=id,
        name=name,
        portion=portion,
        db_match=resolved.db_match,
        per_g=per_g,
        macros=macros,
        macros_low=macros_low,
        macros_high=macros_high,
        kcal_point=kcal_point,
        kcal_low=kcal_low,
        kcal_high=kcal_high,
        kcal_swing=kcal_high - kcal_low,
        macro_swings={key: macros_high[key] - macros_low[key] for key in per_g if key != "kcal"},
        recognition_confidence=recognition_confidence,
        match_confidence=resolved.db_match.match_confidence,
        source=source,
    )


def aggregate(items: list[ScaledItem], swing_mode: str | None = None) -> MealReport:
    """Sum full-precision item numbers, then round the outward report exactly once.

    ``swing_mode`` ``"linear"`` sums the per-item swings (conservative: assumes every item is
    wrong in the same direction); ``"quadrature"`` takes the root-sum-of-squares (errors partly
    cancel). Defaults to ``Settings.swing_aggregation``. The calorie band is the true asymmetric
    ``[sum(low), sum(high)]`` and is independent of ``swing_mode``.
    """
    if swing_mode is None:
        swing_mode = get_settings().swing_aggregation

    # Union of nutrient keys across items, preserving first-seen order (extensible beyond the
    # core five macros).
    keys: list[str] = []
    for item in items:
        for key in item.macros:
            if key not in keys:
                keys.append(key)

    totals: Macros = {key: sum(item.macros.get(key, 0.0) for item in items) for key in keys}
    total_kcal = totals.get("kcal", 0.0)

    total_kcal_swing = combine_swings([item.kcal_swing for item in items], swing_mode)
    total_macro_swings = {
        key: combine_swings([item.macro_swings.get(key, 0.0) for item in items], swing_mode)
        for key in keys
        if key != "kcal"
    }

    band_low = sum(item.kcal_low for item in items)
    band_high = sum(item.kcal_high for item in items)

    out_items: list[ScaledItem] = []
    for item in items:
        share = round(item.kcal_point / total_kcal, 2) if total_kcal else 0.0
        out_items.append(
            item.model_copy(
                update={
                    "macros": _round_macros(item.macros),
                    "macros_low": _round_macros(item.macros_low),
                    "macros_high": _round_macros(item.macros_high),
                    "kcal_point": round(item.kcal_point, MACRO_ROUND),
                    "kcal_low": round(item.kcal_low, MACRO_ROUND),
                    "kcal_high": round(item.kcal_high, MACRO_ROUND),
                    "kcal_swing": round(item.kcal_swing, MACRO_ROUND),
                    "macro_swings": _round_macros(item.macro_swings),
                    "kcal_share": share,
                }
            )
        )

    return MealReport(
        items=out_items,
        totals=_round_macros(totals),
        total_kcal_point=round(total_kcal, MACRO_ROUND),
        total_kcal_swing=round(total_kcal_swing, MACRO_ROUND),
        swing_aggregation="quadrature" if swing_mode == "quadrature" else "linear",
        kcal_band=(round(band_low), round(band_high)),
        total_macro_swings=_round_macros(total_macro_swings),
    )

"""The clarification gate as pure code: report the meal, or pick the questions to ask.

Pass 3 used to be a model call that made this decision on every meal. The rules are threshold
logic, so they run here (design doc, "Notes for tuning"); the model is called only to phrase the
questions picked here, and not at all when the meal passes.

Impact is ``kcal_swing = (grams_high - grams_low) * kcal_per_g``: portion uncertainty times
calorie density, not an item's share of the total. Two failure modes, two question types:

- portion: the item's swing is over ``item_swing_kcal``; or the meal's swing is over
  ``band_tolerance_kcal`` and the item is among the fewest, largest swings whose answers would
  bring it back within tolerance. For a user who tracks a nutrient (protein, say), the same
  rules run on its swing in grams (``macro_item_swing``, ``macro_band_tolerance``), so the
  chicken gets a question even when its calories alone wouldn't.
- identity: a calorically material item (``kcal_high >= material_kcal``) has a low
  ``recognition_confidence`` (photo items only: the user named any item added from notes) or a low
  ``match_confidence``. A wrong identity or a wrong DB match makes ``kcal_per_g`` itself wrong,
  which the portion range cannot show. An item with no DB match always qualifies: it counts as
  0 kcal, but its calories are really unknown.

The output depends only on the ``MealReport``, the ``GateThresholds`` and the questions already
asked this meal: no I/O, no model, no randomness.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from nutripal.nutrition.compute import combine_swings
from nutripal.schemas import (
    Clarification,
    Driver,
    GateOutput,
    GateThresholds,
    Macros,
    MealReport,
    Mode,
    Pass3Output,
    ScaledItem,
)

__all__ = ["evaluate_gate", "apply_phrasing"]


def evaluate_gate(
    report: MealReport,
    thresholds: GateThresholds | None = None,
    *,
    asked: Iterable[tuple[str, str]] = (),
) -> GateOutput:
    """Decide whether ``report`` can be finalized and, if not, which questions to ask.

    Each item gets at most one question per round, identity before portion: a portion answer
    would only rescale a food whose calories per gram are in doubt. Questions are ranked: items
    with no DB match first, then the portion drivers by swing (``kcal_swing``, or with tracked
    nutrients the largest swing relative to its per-item limit), then the other identity doubts
    by ``kcal_high``; at most ``max_questions`` are asked.

    ``asked`` holds the ``(item_id, type)`` pairs already asked this meal. They are never asked
    again (asking "cheese bagel or soft pretzel?" twice can't fix a weak DB match), so the next
    question in line takes their place, and ``finalize`` is True once nothing is left to ask.

    Each question carries a plain fallback wording; ``nutripal.model.run_pass3`` has the model
    rephrase the chosen ones for voice.
    """
    t = thresholds or GateThresholds()
    done = set(asked)
    items = report.items
    tracked = t.tracked_macros()

    portion = _portion_reasons(report, t, done)  # biggest swing first
    identity = {i: why for i, item in enumerate(items) if (why := _identity_reason(item, t))}
    unknown = [i for i in identity if _calories_unknown(items[i])]
    rest = sorted(
        (i for i in identity if i not in portion and i not in unknown),
        key=lambda i: -items[i].kcal_high,
    )

    drivers: list[Driver] = []
    clarifications: list[Clarification] = []
    for i in [*unknown, *portion, *rest]:
        item = items[i]
        reasons: dict[Mode, str] = {
            mode: why
            for mode, why in (("identity", identity.get(i)), ("portion", portion.get(i)))
            if why
        }
        drivers += [_driver(item, mode, why, tracked) for mode, why in reasons.items()]
        mode = next((m for m in reasons if (item.id, m) not in done), None)
        if mode is not None and len(clarifications) < t.max_questions:
            clarifications.append(_clarification(item, mode, tracked))

    return GateOutput(
        gate="needs_clarification" if drivers else "pass",
        total_kcal_point=report.total_kcal_point,
        total_kcal_swing=report.total_kcal_swing,
        total_macro_swings={key: report.total_macro_swings.get(key, 0.0) for key in tracked},
        finalize=not clarifications,
        drivers=drivers,
        clarifications=clarifications,
        notes_for_user_facing_report=_summary(report, drivers, clarifications, tracked),
    )


def apply_phrasing(gate: GateOutput, phrased: Pass3Output) -> GateOutput:
    """Swap the model's wording into ``gate``'s questions, matched by ``item_id``.

    Only the text changes: which items, which question types, their order and every number stay
    as :func:`evaluate_gate` decided. Wording for an item the gate didn't pick is ignored; a
    question the model skipped or left blank keeps its fallback wording.
    """
    wording: dict[str, str] = {}
    for q in phrased.questions:
        if q.question.strip():
            wording.setdefault(q.item_id, q.question.strip())
    clarifications = [
        c.model_copy(update={"question": wording.get(c.item_id, c.question)})
        for c in gate.clarifications
    ]
    return gate.model_copy(update={"clarifications": clarifications})


# --- the two failure modes ------------------------------------------------------------


@dataclass(frozen=True)
class _Metric:
    """A swing the gate keeps within tolerance: calories, or a nutrient the user tracks."""

    key: str  # "kcal", or a nutrient key such as "protein"
    item_limit: float | None
    band_limit: float | None

    @property
    def unit(self) -> str:
        return "kcal" if self.key == "kcal" else f"g {self.key}"

    @property
    def scale(self) -> float:
        """What counts as one unit of concern, to rank calories and grams against each other."""
        return self.item_limit or self.band_limit or 1.0

    def swing(self, item: ScaledItem) -> float:
        return item.kcal_swing if self.key == "kcal" else item.macro_swings.get(self.key, 0.0)

    def total(self, report: MealReport) -> float:
        if self.key == "kcal":
            return report.total_kcal_swing
        return report.total_macro_swings.get(self.key, 0.0)

    def text(self, item: ScaledItem) -> str:
        swing = self.swing(item)
        amount = f"{swing:.0f} kcal" if self.key == "kcal" else f"{swing:.1f} g {self.key}"
        text = f"a {amount} swing"
        density = item.per_g.get(self.key)
        if item.portion is not None and density:
            p = item.portion
            per = f"{density:.1f} kcal/g" if self.key == "kcal" else f"{density:.2f} g {self.key}/g"
            text += f" ({p.grams_low:g}-{p.grams_high:g} g at {per})"
        return text


def _metrics(t: GateThresholds) -> list[_Metric]:
    return [
        _Metric("kcal", t.item_swing_kcal, t.band_tolerance_kcal),
        *(
            _Metric(key, t.macro_item_swing.get(key), t.macro_band_tolerance.get(key))
            for key in t.tracked_macros()
        ),
    ]


def _portion_reasons(
    report: MealReport, t: GateThresholds, done: set[tuple[str, str]]
) -> dict[int, str]:
    """Items whose portion needs pinning down (by position, largest swing first) and why.

    For calories and each tracked nutrient: every item whose swing is over the per-item limit;
    then, while the meal's swing is still over its tolerance, the next-largest swings. An item
    may be a driver for several. The order is each item's largest swing relative to that
    swing's per-item limit; with calories alone, that is ``kcal_swing`` order.
    """
    metrics = _metrics(t)
    reasons: dict[int, list[str]] = {}
    for metric in metrics:
        for i, why in _metric_reasons(report, metric, done).items():
            reasons.setdefault(i, []).append(why)

    def pressure(i: int) -> float:
        return max(metric.swing(report.items[i]) / metric.scale for metric in metrics)

    return {i: "; ".join(reasons[i]) for i in sorted(reasons, key=lambda i: -pressure(i))}


def _metric_reasons(
    report: MealReport, metric: _Metric, done: set[tuple[str, str]]
) -> dict[int, str]:
    """The portion drivers for one swing, largest first.

    Each question is taken to remove its item's swing, so these are the fewest questions that
    would bring the meal back within tolerance. A question already asked can't be asked again,
    so its item's swing stays in the meal's. Swings combine the way the report's total did (sum
    or quadrature).
    """
    swings = [metric.swing(item) for item in report.items]
    band = metric.total(report)
    reasons: dict[int, str] = {}
    for i in sorted(range(len(swings)), key=lambda i: -swings[i]):
        item = report.items[i]
        if metric.swing(item) <= 0:
            break
        if metric.item_limit is not None and metric.swing(item) > metric.item_limit:
            reasons[i] = f"{metric.text(item)}, over {metric.item_limit:g}"
        elif metric.band_limit is not None and band > metric.band_limit:
            reasons[i] = (
                f"{metric.text(item)}; the meal's {band:.0f} {metric.unit} swing is over "
                f"{metric.band_limit:g}"
            )
        else:
            break  # every later swing is smaller, and the meal is within tolerance
        if (item.id, "portion") not in done:
            swings[i] = 0.0
            band = combine_swings(swings, report.swing_aggregation)
    return reasons


def _identity_reason(item: ScaledItem, t: GateThresholds) -> str | None:
    """Why the item's calories per gram may be wrong, or None if they look trustworthy."""
    if _calories_unknown(item):
        return "no database entry found, so its calories are unknown"
    if item.kcal_high < t.material_kcal:
        return None  # too few calories to be worth a question, whatever it is
    doubts = []
    if item.source == "photo" and item.recognition_confidence < t.id_threshold:
        doubts.append(
            f"hard to recognize in the photo (recognition {item.recognition_confidence:.2f}, "
            f"under {t.id_threshold:g})"
        )
    if item.match_confidence is not None and item.match_confidence < t.match_threshold:
        entry = f'"{item.db_match.description}"' if item.db_match else "its entry"
        doubts.append(
            f"the database matched it to {entry}, which may be a different food "
            f"(match {item.match_confidence:.2f}, under {t.match_threshold:g})"
        )
    return "; ".join(doubts) or None


def _calories_unknown(item: ScaledItem) -> bool:
    """No calorie density, as after a DB miss: the item counts as 0 kcal but isn't known to be."""
    return "kcal" not in item.per_g and item.kcal_high == 0


# --- output pieces ---------------------------------------------------------------------


def _tracked_swings(item: ScaledItem, tracked: list[str]) -> Macros:
    return {key: item.macro_swings.get(key, 0.0) for key in tracked}


def _driver(item: ScaledItem, mode: Mode, reason: str, tracked: list[str]) -> Driver:
    return Driver(
        item_id=item.id,
        name=item.name,
        mode=mode,
        kcal_point=item.kcal_point,
        kcal_swing=item.kcal_swing,
        macro_swings=_tracked_swings(item, tracked),
        reason=reason,
    )


def _clarification(item: ScaledItem, mode: Mode, tracked: list[str]) -> Clarification:
    if mode == "portion":
        question = f"Roughly how much {item.name} was there?"
    else:
        question = f"What exactly was the {item.name}?"
    unknown = _calories_unknown(item)
    return Clarification(
        item_id=item.id,
        type=mode,
        question=question,
        removes_kcal_swing=None if unknown else item.kcal_swing,
        removes_macro_swings={} if unknown else _tracked_swings(item, tracked),
    )


def _summary(
    report: MealReport,
    drivers: list[Driver],
    clarifications: list[Clarification],
    tracked: list[str],
) -> str:
    """One line for the user: the estimate, its range, and what is still open."""
    low, high = report.kcal_band
    text = f"About {report.total_kcal_point:.0f} kcal (range {low:.0f}-{high:.0f})"
    for key in tracked:  # e.g. ", 38 g protein (range 31-46)"
        low = sum(item.macros_low.get(key, 0.0) for item in report.items)
        high = sum(item.macros_high.get(key, 0.0) for item in report.items)
        text += f", {report.totals.get(key, 0.0):.0f} g {key} (range {low:.0f}-{high:.0f})"
    names = {d.item_id: d.name for d in drivers}
    if clarifications:
        topics = [
            f"the {names[c.item_id]} portion" if c.type == "portion"
            else f"what the {names[c.item_id]} is"
            for c in clarifications
        ]
        return f"{text}, pending {_join(topics)}."
    if drivers:
        return f"{text}; still uncertain: {_join(list(dict.fromkeys(names.values())))}."
    return f"{text}."


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"

"""The clarification gate as pure code: report the meal, or pick the questions to ask.

Pass 3 used to be a model call that made this decision on every meal. The rules are threshold
logic, so they run here (design doc, "Notes for tuning"); the model is called only to phrase the
questions picked here, and not at all when the meal passes.

Impact is ``kcal_swing = (grams_high - grams_low) * kcal_per_g``: portion uncertainty times
calorie density, not an item's share of the total. Two failure modes, two question types:

- portion: the item's swing is over ``item_swing_kcal``; or the meal's swing is over
  ``band_tolerance_kcal`` and the item is among the fewest, largest swings whose answers would
  bring it back within tolerance.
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
from math import sqrt

from nutripal.schemas import (
    Clarification,
    Driver,
    GateOutput,
    GateThresholds,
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
    with no DB match first, then the portion drivers by ``kcal_swing``, then the other identity
    doubts by ``kcal_high``; at most ``max_questions`` are asked.

    ``asked`` holds the ``(item_id, type)`` pairs already asked this meal. They are never asked
    again (asking "cheese bagel or soft pretzel?" twice can't fix a weak DB match), so the next
    question in line takes their place, and ``finalize`` is True once nothing is left to ask.

    Each question carries a plain fallback wording; ``nutripal.model.run_pass3`` has the model
    rephrase the chosen ones for voice.
    """
    t = thresholds or GateThresholds()
    done = set(asked)
    items = report.items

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
        drivers += [_driver(item, mode, why) for mode, why in reasons.items()]
        mode = next((m for m in reasons if (item.id, m) not in done), None)
        if mode is not None and len(clarifications) < t.max_questions:
            clarifications.append(_clarification(item, mode))

    return GateOutput(
        gate="needs_clarification" if drivers else "pass",
        total_kcal_point=report.total_kcal_point,
        total_kcal_swing=report.total_kcal_swing,
        finalize=not clarifications,
        drivers=drivers,
        clarifications=clarifications,
        notes_for_user_facing_report=_summary(report, drivers, clarifications),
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


def _portion_reasons(
    report: MealReport, t: GateThresholds, done: set[tuple[str, str]]
) -> dict[int, str]:
    """Items whose portion needs pinning down (by position, biggest swing first) and why.

    Every item with a swing over ``item_swing_kcal``; then, while the meal's swing is still over
    ``band_tolerance_kcal``, the next-largest swings. Each question is taken to remove its item's
    swing (``removes_kcal_swing``), so these are the fewest questions that would bring the meal
    back within tolerance. A question already asked can't be asked again, so its item's swing
    stays in the meal's. Swings combine the way the report's total did (sum or quadrature).
    """
    swings = [item.kcal_swing for item in report.items]
    band = report.total_kcal_swing
    reasons: dict[int, str] = {}
    for i in sorted(range(len(swings)), key=lambda i: -swings[i]):
        item = report.items[i]
        if item.kcal_swing <= 0:
            break
        if item.kcal_swing > t.item_swing_kcal:
            reasons[i] = f"{_swing_text(item)}, over {t.item_swing_kcal:g}"
        elif band > t.band_tolerance_kcal:
            reasons[i] = (
                f"{_swing_text(item)}; the meal's {band:.0f} kcal swing is over "
                f"{t.band_tolerance_kcal:g}"
            )
        else:
            break  # every later swing is smaller, and the meal is within tolerance
        if (item.id, "portion") not in done:
            swings[i] = 0.0
            band = _combine(swings, report.swing_aggregation)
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


def _combine(swings: list[float], mode: str) -> float:
    if mode == "quadrature":
        return sqrt(sum(swing * swing for swing in swings))
    return sum(swings)


# --- output pieces ---------------------------------------------------------------------


def _swing_text(item: ScaledItem) -> str:
    text = f"a {item.kcal_swing:.0f} kcal swing"
    if item.portion is not None and item.per_g.get("kcal"):
        p = item.portion
        text += f" ({p.grams_low:g}-{p.grams_high:g} g at {item.per_g['kcal']:.1f} kcal/g)"
    return text


def _driver(item: ScaledItem, mode: Mode, reason: str) -> Driver:
    return Driver(
        item_id=item.id,
        name=item.name,
        mode=mode,
        kcal_point=item.kcal_point,
        kcal_swing=item.kcal_swing,
        reason=reason,
    )


def _clarification(item: ScaledItem, mode: Mode) -> Clarification:
    if mode == "portion":
        question = f"Roughly how much {item.name} was there?"
    else:
        question = f"What exactly was the {item.name}?"
    return Clarification(
        item_id=item.id,
        type=mode,
        question=question,
        removes_kcal_swing=None if _calories_unknown(item) else item.kcal_swing,
    )


def _summary(
    report: MealReport, drivers: list[Driver], clarifications: list[Clarification]
) -> str:
    """One line for the user: the estimate, its range, and what is still open."""
    low, high = report.kcal_band
    text = f"About {report.total_kcal_point:.0f} kcal (range {low:.0f}-{high:.0f})"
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

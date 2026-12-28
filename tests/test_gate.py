"""Tests for the code gate in nutripal.gate: pure functions, so no network, keys or model.

Reports are built with the real deterministic layer (``scale_item`` + ``aggregate``) from
hand-picked portions and densities, so every swing below is (grams_high - grams_low) * kcal/g.
"""
from __future__ import annotations

import pytest

from nutripal.gate import apply_phrasing, evaluate_gate
from nutripal.nutrition import NO_MATCH_DESCRIPTION, ResolvedFood, aggregate, scale_item
from nutripal.schemas import (
    DbMatch,
    GateThresholds,
    Pass3Output,
    PhrasedQuestion,
    Portion,
    ScaledItem,
)


def food(
    id: str,
    name: str,
    grams: float,
    low: float,
    high: float,
    kcal_per_g: float,
    *,
    recognition: float = 0.9,
    match: float = 0.97,
    entry: str | None = None,
    source: str = "photo",
) -> ScaledItem:
    resolved = ResolvedFood(
        db_match=DbMatch(fdc_id=1, description=entry or name, match_confidence=match),
        per_g={"kcal": kcal_per_g},
    )
    return scale_item(
        id=id,
        name=name,
        portion=Portion(grams=grams, grams_low=low, grams_high=high),
        resolved=resolved,
        recognition_confidence=recognition,
        source=source,
    )


def miss(id: str, name: str, grams: float, low: float, high: float) -> ScaledItem:
    """An item the nutrition DB had no entry for: no density, so 0 kcal on paper."""
    resolved = ResolvedFood(
        db_match=DbMatch(fdc_id=None, description=NO_MATCH_DESCRIPTION, match_confidence=0.0)
    )
    return scale_item(
        id=id,
        name=name,
        portion=Portion(grams=grams, grams_low=low, grams_high=high),
        resolved=resolved,
        recognition_confidence=0.8,
    )


def meal(*items: ScaledItem, mode: str = "linear"):
    return aggregate(list(items), swing_mode=mode)


def asks(gate) -> list[tuple[str, str]]:
    return [(c.item_id, c.type) for c in gate.clarifications]


def drives(gate) -> list[tuple[str, str]]:
    return [(d.item_id, d.mode) for d in gate.drivers]


CHICKEN = food("item_1", "chicken breast", 170, 160, 180, 1.65)  # 280.5 kcal, swing 33
RICE = food("item_2", "white rice", 150, 140, 160, 1.3)  # 195 kcal, swing 26
OIL = food("item_3", "olive oil", 10, 5, 15, 8.84)  # 88.4 kcal, swing 88.4
PARSLEY = food("item_4", "parsley", 5, 2, 10, 0.36)  # 1.8 kcal, swing 2.9
BAGEL = food(  # the Nutrition5k pilot case: right food, wrong USDA entry
    "item_1", "cheese bagel", 110, 105, 115, 3.4,
    match=0.44, entry="Pretzels, soft, topped with cheese",
)


# --- pass ------------------------------------------------------------------------------


def test_tight_meal_passes_with_nothing_to_ask():
    gate = evaluate_gate(meal(CHICKEN, RICE))
    assert gate.gate == "pass"
    assert gate.finalize is True
    assert gate.drivers == [] and gate.clarifications == []
    assert gate.total_kcal_point == pytest.approx(475.5)
    assert gate.total_kcal_swing == pytest.approx(59.0)
    assert gate.notes_for_user_facing_report.startswith("About 476 kcal (range ")


def test_empty_meal_passes():
    gate = evaluate_gate(meal())
    assert (gate.gate, gate.finalize, gate.clarifications) == ("pass", True, [])


# --- portion ---------------------------------------------------------------------------


def test_swing_not_share_oil_is_asked_parsley_and_chicken_are_not():
    gate = evaluate_gate(meal(CHICKEN, OIL, PARSLEY))
    # The chicken is 76% of the calories but tightly bounded; the oil is 24% but swings 88 kcal.
    assert asks(gate) == [("item_3", "portion")]
    assert drives(gate) == [("item_3", "portion")]
    oil = gate.clarifications[0]
    assert oil.removes_kcal_swing == pytest.approx(88.4)
    assert "5-15 g at 8.8 kcal/g" in gate.drivers[0].reason
    assert gate.gate == "needs_clarification" and gate.finalize is False
    assert "pending the olive oil portion" in gate.notes_for_user_facing_report


def test_portion_questions_rank_by_swing_and_respect_the_cap():
    items = [
        food("a", "a", 100, 50, 150, 1.0),  # swing 100
        food("b", "b", 200, 100, 300, 1.0),  # swing 200
        food("c", "c", 100, 60, 140, 1.0),  # swing 80
        food("d", "d", 150, 75, 225, 1.0),  # swing 150
    ]
    gate = evaluate_gate(meal(*items))
    assert asks(gate) == [("b", "portion"), ("d", "portion")]  # max_questions = 2
    assert [d.item_id for d in gate.drivers] == ["b", "d", "a", "c"]  # all four still drive
    assert [c.removes_kcal_swing for c in gate.clarifications] == [200, 150]

    three = evaluate_gate(meal(*items), GateThresholds(max_questions=3))
    assert asks(three) == [("b", "portion"), ("d", "portion"), ("a", "portion")]


def test_band_over_tolerance_asks_the_fewest_questions_that_fix_it():
    # Five 30-kcal swings: none is over 60 on its own, but together they sum to 150.
    items = [food(f"item_{n}", f"food {n}", 50, 40, 60, 1.5) for n in range(1, 6)]
    gate = evaluate_gate(meal(*items))
    assert gate.total_kcal_swing == pytest.approx(150.0)
    assert asks(gate) == [("item_1", "portion")]  # 150 - 30 = 120: back within tolerance
    assert "the meal's 150 kcal swing is over 120" in gate.drivers[0].reason

    # Combined in quadrature the same swings are sqrt(5) * 30 = 67 kcal: within tolerance.
    assert evaluate_gate(meal(*items, mode="quadrature")).gate == "pass"


# --- identity --------------------------------------------------------------------------


def test_weak_db_match_raises_an_identity_question():
    # Recognition is fine (0.9) and the portion is tight (34 kcal swing): only the 0.44 match
    # says kcal_per_g may belong to a different food.
    gate = evaluate_gate(meal(BAGEL))
    assert asks(gate) == [("item_1", "identity")]
    reason = gate.drivers[0].reason
    assert '"Pretzels, soft, topped with cheese"' in reason and "0.44" in reason
    assert gate.clarifications[0].removes_kcal_swing == pytest.approx(34.0)
    assert "pending what the cheese bagel is" in gate.notes_for_user_facing_report


def test_low_recognition_raises_an_identity_question():
    curry = food("item_1", "chicken curry", 250, 230, 270, 1.2, recognition=0.45)
    gate = evaluate_gate(meal(curry))
    assert asks(gate) == [("item_1", "identity")]
    assert "hard to recognize in the photo" in gate.drivers[0].reason


def test_items_from_notes_are_never_doubted_for_recognition():
    # Pass 2 gives oil the user mentioned recognition 0.0 (not seen in the photo), but the user
    # named it: ask how much, not what it was.
    oil = food("added_1", "olive oil", 10, 5, 15, 8.84, recognition=0.0, source="notes")
    assert asks(evaluate_gate(meal(oil))) == [("added_1", "portion")]

    tight_oil = food("added_1", "olive oil", 10, 8, 12, 8.84, recognition=0.0, source="notes")
    assert evaluate_gate(meal(tight_oil)).gate == "pass"


def test_immaterial_items_never_get_identity_questions():
    garnish = food(
        "item_1", "parsley", 5, 2, 10, 0.36,
        recognition=0.3, match=0.3, entry="Parsley, freeze-dried",
    )
    assert evaluate_gate(meal(garnish)).gate == "pass"  # 3.6 kcal at most, whatever it is


def test_db_miss_is_asked_first_even_though_it_counts_as_zero():
    sauce = miss("item_5", "mystery sauce", 30, 15, 60)
    gate = evaluate_gate(meal(OIL, sauce))
    assert sauce.kcal_high == 0
    assert asks(gate) == [("item_5", "identity"), ("item_3", "portion")]
    assert gate.clarifications[0].removes_kcal_swing is None  # unknown, not zero
    assert "no database entry" in gate.drivers[0].reason


def test_one_question_per_item_identity_first():
    wide_bagel = food(
        "item_1", "cheese bagel", 110, 80, 140, 3.4,
        match=0.44, entry="Pretzels, soft, topped with cheese",
    )
    report = meal(wide_bagel)
    gate = evaluate_gate(report)
    assert drives(gate) == [("item_1", "identity"), ("item_1", "portion")]
    assert asks(gate) == [("item_1", "identity")]  # a portion answer would rescale a pretzel

    next_round = evaluate_gate(report, asked={("item_1", "identity")})
    assert asks(next_round) == [("item_1", "portion")]


# --- questions already asked -----------------------------------------------------------


def test_asked_questions_are_never_repeated():
    # The oil was asked about but its swing is still 88: nothing else drives, so finalize.
    report = meal(OIL, RICE)
    gate = evaluate_gate(report, asked={("item_3", "portion")})
    assert gate.gate == "needs_clarification"
    assert gate.finalize is True
    assert gate.clarifications == []
    assert drives(gate) == [("item_3", "portion")]
    assert "still uncertain: olive oil" in gate.notes_for_user_facing_report


def test_the_next_question_takes_an_asked_ones_place():
    # Oil + chicken swing 121 kcal. Asking about the oil would fix that, so normally only the oil
    # is asked; once it has been, the chicken is the next-largest swing keeping the meal over.
    report = meal(OIL, CHICKEN)
    assert asks(evaluate_gate(report)) == [("item_3", "portion")]
    again = evaluate_gate(report, asked=[("item_3", "portion")])
    assert asks(again) == [("item_1", "portion")]


# --- thresholds and purity -------------------------------------------------------------


def test_thresholds_come_from_gate_thresholds():
    loose = GateThresholds(item_swing_kcal=100, band_tolerance_kcal=200)
    assert evaluate_gate(meal(CHICKEN, OIL), loose).gate == "pass"
    assert evaluate_gate(meal(BAGEL), GateThresholds(match_threshold=0.4)).gate == "pass"
    curry = food("item_1", "chicken curry", 250, 230, 270, 1.2, recognition=0.45)
    assert evaluate_gate(meal(curry), GateThresholds(id_threshold=0.4)).gate == "pass"
    assert evaluate_gate(meal(OIL), GateThresholds(max_questions=0)).finalize is True


def test_gate_is_a_pure_function_of_its_inputs():
    report = meal(OIL, BAGEL.model_copy(update={"id": "item_9"}), PARSLEY)
    before = report.model_dump()
    first, second = evaluate_gate(report), evaluate_gate(report)
    assert first == second
    assert report.model_dump() == before


# --- phrasing --------------------------------------------------------------------------


def test_apply_phrasing_changes_only_the_wording():
    gate = evaluate_gate(meal(OIL, miss("item_5", "mystery sauce", 30, 15, 60)))
    phrased = Pass3Output(
        questions=[
            PhrasedQuestion(item_id="item_3", question=" About a tablespoon of oil, or two? "),
            PhrasedQuestion(item_id="item_5", question="   "),  # blank: keep the fallback
            PhrasedQuestion(item_id="item_99", question="A question nobody chose?"),
        ]
    )
    out = apply_phrasing(gate, phrased)
    assert [c.question for c in out.clarifications] == [
        "What exactly was the mystery sauce?",
        "About a tablespoon of oil, or two?",
    ]
    assert asks(out) == asks(gate)
    assert [c.removes_kcal_swing for c in out.clarifications] == [None, pytest.approx(88.4)]
    assert out.model_dump(exclude={"clarifications"}) == gate.model_dump(
        exclude={"clarifications"}
    )


# --- tracked nutrients (protein) -----------------------------------------------------------


def lean(id: str, name: str, low: float, high: float, kcal_per_g: float, protein_per_g: float):
    """An item with protein too, for the protein-tracking gate."""
    resolved = ResolvedFood(
        db_match=DbMatch(fdc_id=1, description=name, match_confidence=0.97),
        per_g={"kcal": kcal_per_g, "protein": protein_per_g},
    )
    return scale_item(
        id=id,
        name=name,
        portion=Portion(grams=(low + high) / 2, grams_low=low, grams_high=high),
        resolved=resolved,
        recognition_confidence=0.9,
    )


# 100-135 g of chicken breast: a 58 kcal swing (under 60) but 10.9 g of protein (over 10).
LEAN_CHICKEN = lean("item_1", "chicken breast", 100, 135, 1.65, 0.31)
TOAST = lean("item_2", "toast", 25, 45, 2.9, 0.09)  # 58 kcal swing, 1.8 g protein


def test_protein_tracking_asks_about_a_portion_calories_alone_would_pass():
    report = meal(LEAN_CHICKEN)
    assert evaluate_gate(report).gate == "pass"  # calories only: 58 kcal is fine

    gate = evaluate_gate(report, GateThresholds.for_protein_tracking())
    assert asks(gate) == [("item_1", "portion")]
    assert "10.9 g protein swing (100-135 g at 0.31 g protein/g), over 10" in gate.drivers[0].reason
    question = gate.clarifications[0]
    assert question.removes_kcal_swing == pytest.approx(57.8)
    assert question.removes_macro_swings == {"protein": pytest.approx(10.9)}
    assert gate.total_macro_swings == {"protein": pytest.approx(10.9)}
    assert ", 36 g protein (range 31-42)" in gate.notes_for_user_facing_report


def test_protein_band_asks_the_fewest_largest_protein_swings():
    # Egg whites, 0.52 kcal/g: three ~8 g protein swings, none over 10 alone and only ~39 kcal
    # each (117 in all, within 120), but 25 g of protein together, over 20.
    whites = [lean(f"item_{n}", f"egg whites {n}", 100, 173 + n, 0.52, 0.11) for n in (1, 2, 3)]
    report = meal(*whites)
    assert evaluate_gate(report).gate == "pass"
    gate = evaluate_gate(report, GateThresholds.for_protein_tracking())
    assert asks(gate) == [("item_3", "portion")]  # the largest; the other two leave 16.4 g
    assert "the meal's 25 g protein swing is over 20" in gate.drivers[0].reason


def test_questions_rank_by_swing_relative_to_its_limit():
    # Both calorie swings are over 50, the toast's a little more (58 vs 57.8 kcal). Against a
    # protein limit of 8 g, the chicken's 10.9 g presses harder still, so it comes first.
    report = meal(TOAST, LEAN_CHICKEN)
    calories = GateThresholds(item_swing_kcal=50)
    assert asks(evaluate_gate(report, calories)) == [("item_2", "portion"), ("item_1", "portion")]
    protein = GateThresholds.for_protein_tracking(
        item_swing_kcal=50, macro_item_swing={"protein": 8}
    )
    assert asks(evaluate_gate(report, protein)) == [("item_1", "portion"), ("item_2", "portion")]


def test_untracked_nutrients_change_nothing():
    report = meal(LEAN_CHICKEN, TOAST)
    gate = evaluate_gate(report)
    assert gate.total_macro_swings == {}
    assert all(c.removes_macro_swings == {} for c in gate.clarifications)
    assert "protein" not in gate.notes_for_user_facing_report
    assert report.total_macro_swings["protein"] == pytest.approx(10.9 + 1.8)

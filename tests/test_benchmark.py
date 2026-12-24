"""Tests for the Nutrition5k benchmark harness: dataset parsing, pairing and scoring.

No network: downloads run against ``httpx.MockTransport`` and USDA lookups against a fake DB.
Metadata rows follow the documented Nutrition5k layout.
"""
from __future__ import annotations

import httpx
import pytest

from nutripal.benchmark import nutrition5k as n5k
from nutripal.benchmark.scoring import (
    ItemPair,
    baseline_means,
    correlation,
    food_words,
    format_report,
    pair_items,
    pass1_without_notes,
    predictions_csv,
    score_dish,
    spearman,
    summarize,
)
from nutripal.nutrition import build_meal_report
from nutripal.nutrition.types import FoodHit
from nutripal.schemas import Pass1Output

ROWS = [
    # dish_id, kcal, mass, fat, carb, protein, then 7 fields per ingredient (as in the real
    # files; the dataset README's num_ingrs column doesn't exist)
    "dish_1,360.0,250.0,4.0,42.0,35.0,"
    "ingr_0000000001,white rice,150.0,195.0,0.4,42.0,4.0,"
    "ingr_0000000002,chicken,100.0,165.0,3.6,0.0,31.0",
    "dish_2,200.0,100.0,10.0,20.0,5.0,ingr_0000000003,white rice,100.0,130.0,0.3,28.0,2.7",
]


class FakeDB:
    """Per-100 g nutrients by keyword, in the shape of the USDA client's results."""

    PER_100G = {
        "rice": {"kcal": 130.0, "protein": 2.7, "carb": 28.0, "fat": 0.3},
        "chicken": {"kcal": 165.0, "protein": 31.0, "carb": 0.0, "fat": 3.6},
    }

    def search(self, query, *, prep=None):
        for key, per_100g in self.PER_100G.items():
            if key in query:
                return FoodHit(fdc_id=key, description=key, per_100g=per_100g, score=1.0)
        return None


def make_pass1(*items):
    """``items``: (name, db_query, grams, grams_low, grams_high, portion_confidence)."""
    return Pass1Output.model_validate(
        {
            "items": [
                {
                    "id": f"item_{n}",
                    "name": name,
                    "state": "cooked",
                    "db_query": query,
                    "portion": {"grams": grams, "grams_low": low, "grams_high": high},
                    "recognition_confidence": 0.9,
                    "portion_confidence": confidence,
                }
                for n, (name, query, grams, low, high, confidence) in enumerate(items, start=1)
            ],
            "scene": {},
        }
    )


def report_for(pass1):
    return build_meal_report(pass1_without_notes(pass1), db=FakeDB(), swing_mode="linear")


# --- dataset ------------------------------------------------------------------------------


def test_parse_dish_metadata_reads_totals_and_ingredients():
    dishes, problems = n5k.parse_dish_metadata(ROWS)
    dish = dishes["dish_1"]
    assert (dish.kcal, dish.mass, dish.fat, dish.carb, dish.protein) == (360, 250, 4, 42, 35)
    assert [(i.name, i.grams) for i in dish.ingredients] == [("white rice", 150), ("chicken", 100)]
    assert dishes["dish_2"].ingredients[0].kcal == 130
    assert problems == []


def test_parse_dish_metadata_reports_rows_it_cannot_read():
    rows = [
        "dish_id,total_calories,total_mass,total_fat,total_carb,total_protein",
        "dish_3,100,50,1,2,3,ingr_1,rice,50,65,0.1",  # ingredient cut short
        "",
        *ROWS,
    ]
    dishes, problems = n5k.parse_dish_metadata(rows)
    assert sorted(dishes) == ["dish_1", "dish_2"]
    assert len(problems) == 2
    assert "dish_3" in problems[1] and "5 ingredient fields" in problems[1]


def test_shuffled_order_is_fixed_by_the_seed():
    ids = [f"dish_{n}" for n in range(50)]
    order = n5k.shuffled(ids, seed=0)
    assert order == n5k.shuffled(reversed(ids), seed=0)  # input order doesn't matter
    assert sorted(order) == sorted(ids)
    assert order != n5k.shuffled(ids, seed=1)


def test_download_mirrors_the_bucket_and_skips_files_already_present(tmp_path):
    requested = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if "dish_gone" in request.url.path:
            return httpx.Response(404)
        return httpx.Response(200, content=b"png bytes")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    path = n5k.overhead_rgb("dish_1")

    assert n5k.download(path, tmp_path, client) == "downloaded"
    assert (tmp_path / path).read_bytes() == b"png bytes"
    assert n5k.download(path, tmp_path, client) == "present"
    assert n5k.download(n5k.overhead_rgb("dish_gone"), tmp_path, client) == "missing"

    assert requested == [
        "/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/dish_1/rgb.png",
        "/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/dish_gone/rgb.png",
    ]
    assert not list(tmp_path.rglob("*.part"))


# --- pairing ------------------------------------------------------------------------------


def test_food_words_ignore_preparation_and_qualifiers():
    assert food_words("grilled chicken breast, boneless") == {"chicken", "breast"}
    assert food_words("roasted potatoes") == {"potato"}


def test_pairing_is_one_to_one_and_best_match_first():
    dishes, _ = n5k.parse_dish_metadata(ROWS)
    pass1 = make_pass1(
        ("brown rice", "brown rice cooked", 150, 100, 200, 0.6),
        ("white rice", "white rice cooked", 140, 100, 200, 0.6),
        ("grilled chicken breast", "chicken breast grilled", 120, 90, 150, 0.8),
        ("parsley", "parsley fresh", 2, 1, 3, 0.9),
    )
    pairs = pair_items(pass1.items, dishes["dish_1"].ingredients)
    assert {(p.item, p.ingredient) for p in pairs} == {
        ("white rice", "white rice"),  # the exact match wins; "brown rice" is left unpaired
        ("grilled chicken breast", "chicken"),
    }


def test_item_pair_error_and_range():
    pair = ItemPair("rice", "white rice", 120, 100, 200, 150, 0.6)
    assert pair.error_pct == 20.0
    assert pair.in_range
    assert not ItemPair("rice", "white rice", 120, 100, 140, 150, 0.6).in_range


# --- statistics ---------------------------------------------------------------------------


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 45]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9487, abs=1e-4)  # ties
    assert spearman([1, 1, 1], [1, 2, 3]) is None
    assert spearman([1, 2], [2, 1]) is None
    with pytest.raises(ValueError):
        spearman([1, 2, 3], [1, 2])


def test_correlation_p_value_separates_signal_from_noise():
    x = list(range(12))
    strong = correlation(x, [v + (v % 3) * 0.1 for v in x])
    assert strong["rho"] == pytest.approx(1.0) and strong["p"] < 0.01
    noise = correlation(x, [5, 11, 0, 7, 2, 9, 4, 1, 10, 3, 8, 6])
    assert abs(noise["rho"]) < 0.3 and noise["p"] > 0.3
    assert correlation(x, [5, 11, 0, 7, 2, 9, 4, 1, 10, 3, 8, 6]) == noise  # seeded
    assert correlation([1, 2], [1, 2]) == {"n": 2, "rho": None, "p": None}


# --- scoring ------------------------------------------------------------------------------


def test_pass1_without_notes_keeps_every_item_as_seen():
    pass1 = make_pass1(("white rice", "white rice cooked", 150, 100, 200, 0.6))
    pass2 = pass1_without_notes(pass1)
    (item,) = pass2.items
    assert (item.db_query, item.portion, item.portion_confidence) == (
        "white rice cooked",
        pass1.items[0].portion,
        0.6,
    )
    assert item.reconciliation.signal == "irrelevant"
    assert pass2.added_from_notes == []


def test_score_dish_compares_the_estimate_with_ground_truth():
    dishes, _ = n5k.parse_dish_metadata(ROWS)
    pass1 = make_pass1(
        ("white rice", "white rice cooked", 150, 100, 200, 0.6),
        ("chicken", "chicken breast", 100, 80, 120, 0.8),
        ("mystery sauce", "sauce", 10, 5, 20, 0.3),  # FakeDB has no match: 0 kcal
    )
    score = score_dish(dishes["dish_1"], pass1, report_for(pass1))

    assert score.predicted["mass"] == 260
    assert score.predicted["kcal"] == pytest.approx(195 + 165)
    assert score.predicted["protein"] == pytest.approx(4.05 + 31, abs=0.1)
    assert score.mass_range == (185, 340)
    assert score.confidence == pytest.approx((150 * 0.6 + 100 * 0.8 + 10 * 0.3) / 260)
    assert score.unresolved == 1
    assert {(p.item, p.ingredient) for p in score.pairs} == {
        ("white rice", "white rice"),
        ("chicken", "chicken"),
    }


def test_summary_uses_the_official_definitions():
    dishes, _ = n5k.parse_dish_metadata(ROWS)
    first = make_pass1(("white rice", "white rice cooked", 150, 100, 200, 0.6),
                       ("chicken", "chicken breast", 100, 80, 120, 0.8))
    second = make_pass1(("white rice", "white rice cooked", 50, 40, 80, 0.5))
    scores = [
        score_dish(dishes["dish_1"], first, report_for(first)),    # 360 kcal: exact
        score_dish(dishes["dish_2"], second, report_for(second)),  # 65 kcal vs 200
    ]
    baseline = baseline_means(dishes, ["dish_1", "dish_2", "dish_unknown"])
    summary = summarize(scores, baseline=baseline)

    kcal = summary["accuracy"]["kcal"]
    assert kcal["mae"] == pytest.approx(135 / 2)
    assert kcal["mae_pct"] == pytest.approx(100 * (135 / 2) / ((360 + 200) / 2))  # MAE / mean
    assert kcal["bias"] == pytest.approx(-135 / 2)
    assert baseline["kcal"] == 280
    assert kcal["baseline_mae_pct"] == pytest.approx(100 * 80 / 280)
    assert summary["accuracy"]["mass"]["mae"] == pytest.approx(25)

    assert summary["coverage"]["dish_grams"] == 50  # dish_2's 100 g is outside 40-80 g
    assert summary["coverage"]["item_grams"] == pytest.approx(100 * 2 / 3)
    assert summary["pairing"] == {"items": 3, "paired": 3, "true_grams_paired_pct": 100.0}
    assert summary["ratios"]["mass"] == pytest.approx((1.0 + 0.5) / 2)
    bands = {b["band"]: b["items"] for b in summary["calibration"]["confidence_bands"]}
    assert bands == {"0.0-0.4": 0, "0.4-0.7": 2, "0.7-0.9": 1, "0.9-1.0": 0}
    assert summarize([]) == {"dishes": 0}


def test_summary_flags_labels_that_disagree_with_the_photo():
    dishes, _ = n5k.parse_dish_metadata(ROWS)
    big = make_pass1(("white rice", "white rice cooked", 400, 300, 500, 0.5))  # truth: 100 g
    scores = [score_dish(dishes["dish_2"], big, report_for(big))]
    summary = summarize(scores)
    assert summary["suspect_labels"] == ["dish_2"]
    for check in ("relative_swing_vs_relative_error", "item_width_vs_error",
                  "kcal_estimate_vs_kcal_error"):
        assert summary["calibration"][check] == {"n": 1, "rho": None, "p": None}

    report = format_report(summary, {"excluded": [{"dish_id": "dish_7", "reason": "soup"}]}, scores)
    assert "Check these labels against their photos" in report and "dish_2." in report
    assert "- dish_7: soup" in report


def test_predictions_csv_matches_the_official_eval_script():
    dishes, _ = n5k.parse_dish_metadata(ROWS)
    pass1 = make_pass1(("white rice", "white rice cooked", 50, 40, 80, 0.5))
    score = score_dish(dishes["dish_2"], pass1, report_for(pass1))
    # dish_id, calories, mass, fat, carb, protein - the order compute_eval_statistics.py reads.
    # Macro totals come from the meal report, which rounds them to 0.1 g.
    assert predictions_csv([score]) == "dish_2,65.00,50.00,0.10,14.00,1.40\n"


def test_format_report_handles_a_tiny_run():
    dishes, _ = n5k.parse_dish_metadata(ROWS)
    pass1 = make_pass1(("white rice", "white rice cooked", 50, 40, 80, 0.5))
    scores = [score_dish(dishes["dish_2"], pass1, report_for(pass1))]
    meta = {"split": "test", "seed": 0, "model": "claude-opus-5-5", "cost_usd": 0.02,
            "spent_usd": 0.02, "failures": [{"dish_id": "dish_9", "stage": "pass1",
                                             "error": "PassError: refused"}]}
    report = format_report(summarize(scores), meta, scores)
    assert "| kcal (kcal) | 135 |" in report
    assert "n/a (n = 1)" in report  # too few points for a correlation
    assert "dish_9 (pass1): PassError: refused" in report
    assert format_report({"dishes": 0}, meta, []).startswith("# Nutrition5k benchmark: 0 plates")

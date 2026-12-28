"""Tests for the Nutrition5k benchmark harness: dataset parsing, pairing and scoring.

No network: downloads run against ``httpx.MockTransport`` and USDA lookups against a fake DB.
Metadata rows follow the documented Nutrition5k layout.
"""
from __future__ import annotations

import dataclasses
import json

import httpx
import pytest

from nutripal.benchmark import nutrition5k as n5k
from nutripal.benchmark.scoring import (
    DishScore,
    ItemPair,
    baseline_means,
    compare_runs,
    correlation,
    food_words,
    format_comparison,
    format_report,
    pair_items,
    pass1_without_notes,
    predictions_csv,
    score_dish,
    sign_test,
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

    def search(self, query, *, prep=None, brand=None):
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


# --- side photos --------------------------------------------------------------------------


def test_side_files_never_take_a_name_the_bucket_uses():
    video = n5k.side_video("dish_1", "A")
    head, still = n5k.side_head("dish_1", "A"), n5k.side_still("dish_1", "A")
    assert video == "imagery/side_angles/dish_1/camera_A.h264"
    assert len({video, head, still}) == 3
    assert head.startswith("imagery/side_angles/dish_1/")
    assert still.startswith("imagery/side_angles/dish_1/")


def test_parse_cameras():
    assert n5k.parse_cameras("A,C") == ("A", "C")
    assert n5k.parse_cameras("c a c") == ("C", "A")
    for bad in ("", "E", "A,Z"):
        with pytest.raises(ValueError):
            n5k.parse_cameras(bad)


def test_partial_download_asks_for_a_range_and_keeps_its_own_name(tmp_path):
    ranges = []

    def handler(request: httpx.Request) -> httpx.Response:
        ranges.append(request.headers.get("range"))
        if "ignores_range" in request.url.path:
            return httpx.Response(200, content=b"0123456789abcdefghij")  # the whole file
        return httpx.Response(206, content=b"0123456789")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    video, head = n5k.side_video("dish_1", "A"), n5k.side_head("dish_1", "A")

    assert n5k.download(video, tmp_path, client, first_bytes=10, save_as=head) == "downloaded"
    assert (tmp_path / head).read_bytes() == b"0123456789"
    assert not (tmp_path / video).exists()  # a partial file never sits under the bucket's name
    assert ranges == ["bytes=0-9"]

    n5k.download(n5k.side_video("ignores_range", "A"), tmp_path, client, first_bytes=10,
                 save_as="cut.h264")
    assert (tmp_path / "cut.h264").read_bytes() == b"0123456789"  # trimmed to what was asked

    with pytest.raises(ValueError):
        n5k.download(video, tmp_path, client, first_bytes=10)


def test_ensure_side_still_fetches_a_longer_head_when_the_first_frame_is_cut_off(
    tmp_path, monkeypatch
):
    video = bytes(range(40))  # stands in for a 40-byte side video
    ranges = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "dish_gone" in request.url.path:
            return httpx.Response(404)
        ranges.append(request.headers["range"])
        end = int(request.headers["range"].rsplit("-", 1)[1])
        return httpx.Response(206, content=video[: end + 1])

    def fake_extract(head, still):  # frame 0 counts as whole once 20 bytes are in
        still.write_bytes(b"jpeg")
        return 2 if head.stat().st_size >= 20 else 1

    monkeypatch.setattr(n5k, "SIDE_HEAD_BYTES", 10)
    monkeypatch.setattr(n5k, "extract_still", fake_extract)
    client = httpx.Client(transport=httpx.MockTransport(handler))

    assert n5k.ensure_side_still("dish_1", "A", tmp_path, client) == "downloaded"
    assert ranges == ["bytes=0-9", "bytes=0-39"]  # 10 bytes cut frame 0 off; 4x is enough
    assert (tmp_path / n5k.side_still("dish_1", "A")).exists()
    assert n5k.ensure_side_still("dish_1", "A", tmp_path, client) == "present"
    assert ranges == ["bytes=0-9", "bytes=0-39"]
    assert n5k.ensure_side_still("dish_gone", "A", tmp_path, client) == "missing"


def test_pick_plates_can_require_side_stills(tmp_path):
    for name, text in ((n5k.SPLITS["test"], "dish_1\ndish_2\n"),
                       (n5k.overhead_rgb("dish_1"), "png"),
                       (n5k.overhead_rgb("dish_2"), "png"),
                       (n5k.side_still("dish_2", "A"), "jpeg"),
                       (n5k.side_still("dish_2", "C"), "jpeg")):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    dishes, _ = n5k.parse_dish_metadata(ROWS)

    picked, _ = n5k.pick_plates(tmp_path, "test", 0, 5, dishes)
    assert sorted(picked) == ["dish_1", "dish_2"]
    assert n5k.pick_plates(tmp_path, "test", 0, 5, dishes, ("A", "C"))[0] == ["dish_2"]


def write_test_video(path, frames=3, width=64, height=48):
    """A raw H.264 video whose top half is white and bottom half black, as a camera filmed it.
    Returns the size of each encoded frame."""
    av = pytest.importorskip("av")
    try:
        av.codec.Codec("libx264", "w")
    except Exception:
        pytest.skip("this PyAV build can't encode H.264")
    sizes = []
    with av.open(str(path), mode="w", format="h264") as out:
        stream = out.add_stream("libx264", rate=10)
        stream.codec_context.width, stream.codec_context.height = width, height
        stream.codec_context.pix_fmt = "yuv420p"
        for index in range(frames):
            frame = av.VideoFrame(width, height, "yuv420p")
            for plane, (top, bottom) in zip(frame.planes, [(235, 16), (128, 128), (128, 128)],
                                            strict=True):
                plane.update(b"".join(
                    bytes([top if row < plane.height // 2 else bottom]) * plane.line_size
                    for row in range(plane.height)
                ))
            frame.pts = index
            for packet in stream.encode(frame):
                sizes.append(packet.size)
                out.mux(packet)
        for packet in stream.encode(None):
            sizes.append(packet.size)
            out.mux(packet)
    return sizes


def test_extract_still_turns_the_side_camera_frame_upright(tmp_path):
    video = tmp_path / "camera_A.h264"
    sizes = write_test_video(video)
    av = pytest.importorskip("av")
    still = tmp_path / "still.jpg"

    assert n5k.extract_still(video, still, width=32) == 2  # a second frame: frame 0 is whole

    with av.open(str(still)) as container:
        frame = next(container.decode(video=0)).reformat(format="gray")
    assert (frame.width, frame.height) == (32, 24)
    plane = frame.planes[0]
    pixels = bytes(plane)
    rows = [pixels[r * plane.line_size: r * plane.line_size + frame.width]
            for r in range(frame.height)]
    top = sum(map(sum, rows[:6])) / (6 * frame.width)
    bottom = sum(map(sum, rows[-6:])) / (6 * frame.width)
    assert top < 60 and bottom > 200  # the camera's upside-down picture is turned over

    cut = tmp_path / "cut.h264"
    cut.write_bytes(video.read_bytes()[: sizes[0] // 2])  # ends halfway through frame 0
    assert n5k.extract_still(cut, tmp_path / "cut.jpg") < 2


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
            "spent_usd": 0.02, "photos": "overhead + side A, C",
            "failures": [{"dish_id": "dish_9", "stage": "pass1", "error": "PassError: refused"}]}
    report = format_report(summarize(scores), meta, scores)
    assert "Photos per plate: overhead + side A, C." in report
    assert "| kcal (kcal) | 135 |" in report
    assert "n/a (n = 1)" in report  # too few points for a correlation
    assert "dish_9 (pass1): PassError: refused" in report
    assert format_report({"dishes": 0}, meta, []).startswith("# Nutrition5k benchmark: 0 plates")


# --- comparing runs -----------------------------------------------------------------------


def test_dish_score_survives_a_round_trip_through_json():
    dishes, _ = n5k.parse_dish_metadata(ROWS)
    pass1 = make_pass1(("white rice", "white rice cooked", 150, 100, 200, 0.6),
                       ("chicken", "chicken breast", 100, 80, 120, 0.8))
    score = score_dish(dishes["dish_1"], pass1, report_for(pass1))
    assert DishScore.from_dict(json.loads(json.dumps(score.to_dict()))) == score


def test_sign_test():
    assert sign_test(10, 0) == pytest.approx(2 / 1024)
    assert sign_test(7, 3) == pytest.approx(2 * (1 + 10 + 45 + 120) / 1024)
    assert sign_test(5, 5) == 1.0
    assert sign_test(0, 0) is None


def test_compare_runs_counts_the_plates_each_run_got_closer_on():
    dishes, _ = n5k.parse_dish_metadata(ROWS)  # dish_1: 250 g, 360 kcal; dish_2: 100 g, 200 kcal

    def scored(dish_id, rice_grams):  # rice is 1.3 kcal/g in the fake DB
        pass1 = make_pass1(("white rice", "white rice cooked", rice_grams, rice_grams * 0.8,
                            rice_grams * 1.2, 0.5))
        return score_dish(dishes[dish_id], pass1, report_for(pass1))

    overhead = [scored("dish_1", 400), scored("dish_2", 150)]
    overhead.append(dataclasses.replace(overhead[1], dish_id="dish_3"))  # only in this run
    with_side = [scored("dish_1", 260), scored("dish_2", 120)]
    result = compare_runs(overhead, with_side)

    assert (result["shared"], result["only_a"], result["only_b"]) == (2, 1, 0)
    assert result["a"]["dishes"] == result["b"]["dishes"] == 2
    # Weight: 150 -> 10 g off on dish_1, 50 -> 20 g off on dish_2; both closer with side photos.
    assert result["paired"]["mass"] == {"b_closer": 2, "a_closer": 0, "ties": 0,
                                        "median_change": -85.0, "sign_test_p": 0.5}
    # Calories: dish_1 160 -> 22 kcal off, but dish_2 5 -> 44 kcal off.
    kcal = result["paired"]["kcal"]
    assert (kcal["b_closer"], kcal["a_closer"], kcal["sign_test_p"]) == (1, 1, 1.0)

    text = format_comparison(result, "overhead", "overhead + side A, C")
    assert text.startswith("# Comparison on 2 shared plates")
    assert "- A: overhead (1 more plates not compared)" in text
    assert "| mass | 2 | 0 | 0 | -85 g | 0.500 |" in text
    assert "| mass MAE % |" in text
    assert format_comparison(compare_runs(overhead[:1], with_side[1:]), "a", "b").count("|") == 0

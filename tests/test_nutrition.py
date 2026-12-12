"""Tests for the Phase 1 deterministic nutrition layer.

Network is never touched: a ``FakeDB`` implements the ``NutritionDB`` protocol with fixed
per-100g nutrients, so the arithmetic (resolve -> scale -> aggregate -> report) is verified
against exact hand-computed numbers.
"""
from __future__ import annotations

import pytest

from nutripal.config import get_settings
from nutripal.nutrition import (
    NO_MATCH_DESCRIPTION,
    ResolutionCache,
    ResolvedFood,
    USDAFoodDataCentral,
    aggregate,
    build_meal_report,
    default_db_and_cache,
    resolve_food,
    scale_item,
)
from nutripal.nutrition.client import _match_score
from nutripal.nutrition.types import FoodHit
from nutripal.schemas import Pass2Output, Portion

# per-100g fixtures (USDA-ish).
CHICKEN = FoodHit(
    fdc_id=1,
    description="Chicken, broilers or fryers, breast, grilled",
    per_100g={"kcal": 165, "protein": 31, "carb": 0, "fat": 3.6, "fiber": 0},
    score=0.9,
)
RICE = FoodHit(
    fdc_id=2,
    description="Rice, white, cooked",
    per_100g={"kcal": 130, "protein": 2.7, "carb": 28, "fat": 0.3, "fiber": 0.4},
    score=0.8,
)
OIL = FoodHit(
    fdc_id=3,
    description="Oil, olive",
    per_100g={"kcal": 884, "protein": 0, "carb": 0, "fat": 100, "fiber": 0},
    score=0.7,
)


class FakeDB:
    """Substring-matched fake nutrition DB that records every call."""

    def __init__(self, table: dict[str, FoodHit]):
        self.table = table
        self.calls: list[tuple[str, str | None]] = []

    def search(self, query: str, *, prep: str | None = None) -> FoodHit | None:
        self.calls.append((query, prep))
        q = query.lower()
        for needle, hit in self.table.items():
            if needle in q:
                return hit
        return None


def _pass2_item(**over):
    base = dict(
        id="item_1",
        name="grilled chicken breast",
        state="grilled",
        db_query="chicken breast grilled skinless",
        portion=Portion(grams=170, grams_low=150, grams_high=190),
        recognition_confidence=0.95,
        portion_confidence=0.85,
        overall_confidence=0.88,
        reconciliation={"signal": "agrees", "action": "ok"},
    )
    base.update(over)
    return base


def _added_oil(**over):
    base = dict(
        name="olive oil",
        db_query="olive oil",
        portion=Portion(grams=10, grams_low=5, grams_high=15),
        portion_confidence=0.4,
        overall_confidence=0.4,
        reconciliation={"signal": "adds_unseen_detail", "action": "added cooking oil"},
    )
    base.update(over)
    return base


# --- resolve ---------------------------------------------------------------


def test_resolve_converts_per_100g_to_per_gram():
    db = FakeDB({"chicken": CHICKEN})
    resolved = resolve_food("chicken breast grilled skinless", "grilled", db=db)
    assert resolved.per_g["kcal"] == pytest.approx(1.65)
    assert resolved.per_g["protein"] == pytest.approx(0.31)
    assert resolved.kcal_per_g == pytest.approx(1.65)
    assert resolved.db_match.match_confidence == 0.9
    assert db.calls == [("chicken breast grilled skinless", "grilled")]


def test_resolve_miss_returns_zero_density_and_zero_confidence():
    db = FakeDB({})
    resolved = resolve_food("unicorn steak", None, db=db)
    assert resolved.per_g == {}
    assert resolved.db_match.match_confidence == 0.0
    assert resolved.db_match.description == NO_MATCH_DESCRIPTION


def test_resolve_uses_cache_on_second_call():
    db = FakeDB({"chicken": CHICKEN})
    with ResolutionCache(":memory:") as cache:
        first = resolve_food("chicken", "grilled", db=db, cache=cache)
        second = resolve_food("chicken", "grilled", db=db, cache=cache)
    assert first == second
    assert len(db.calls) == 1  # second served from cache, DB not hit again


# --- scale -----------------------------------------------------------------


def test_scale_item_math_and_swing():
    db = FakeDB({"chicken": CHICKEN})
    resolved = resolve_food("chicken", "grilled", db=db)
    item = scale_item(
        id="item_1",
        name="chicken",
        portion=Portion(grams=170, grams_low=150, grams_high=190),
        resolved=resolved,
        recognition_confidence=0.95,
    )
    assert item.kcal_point == pytest.approx(280.5)   # 170 * 1.65
    assert item.kcal_low == pytest.approx(247.5)     # 150 * 1.65
    assert item.kcal_high == pytest.approx(313.5)    # 190 * 1.65
    assert item.kcal_swing == pytest.approx(66.0)    # (190-150) * 1.65
    assert item.macros["protein"] == pytest.approx(52.7)
    assert item.match_confidence == 0.9
    assert item.source == "photo"


def test_scale_item_on_miss_is_all_zero():
    resolved = resolve_food("nope", None, db=FakeDB({}))
    item = scale_item(
        id="x",
        name="nope",
        portion=Portion(grams=100, grams_low=50, grams_high=150),
        resolved=resolved,
        recognition_confidence=0.2,
    )
    assert item.kcal_point == 0.0
    assert item.kcal_swing == 0.0
    assert item.macros == {}


# --- aggregate -------------------------------------------------------------


def _two_items():
    db = FakeDB({"chicken": CHICKEN, "olive": OIL})
    chicken = scale_item(
        id="item_1",
        name="chicken",
        portion=Portion(grams=170, grams_low=150, grams_high=190),
        resolved=resolve_food("chicken", "grilled", db=db),
        recognition_confidence=0.95,
    )
    oil = scale_item(
        id="item_2",
        name="olive oil",
        portion=Portion(grams=10, grams_low=5, grams_high=15),
        resolved=resolve_food("olive oil", None, db=db),
        recognition_confidence=0.0,
        source="notes",
    )
    return [chicken, oil]


def test_aggregate_linear_band_and_shares():
    report = aggregate(_two_items(), swing_mode="linear")
    assert report.total_kcal_point == pytest.approx(368.9)   # 280.5 + 88.4
    assert report.total_kcal_swing == pytest.approx(154.4)   # 66.0 + 88.4
    assert report.kcal_band == (292, 446)                    # round(247.5+44.2), round(313.5+132.6)
    assert report.totals["fat"] == pytest.approx(16.1)       # 6.12 + 10.0 -> rounded
    shares = {i.id: i.kcal_share for i in report.items}
    assert shares == {"item_1": 0.76, "item_2": 0.24}


def test_aggregate_quadrature_shrinks_swing():
    report = aggregate(_two_items(), swing_mode="quadrature")
    # sqrt(66^2 + 88.4^2) = 110.3
    assert report.total_kcal_swing == pytest.approx(110.3, abs=0.05)
    assert report.total_kcal_swing < 154.4  # quadrature never exceeds linear


def test_aggregate_empty_is_safe():
    report = aggregate([], swing_mode="linear")
    assert report.total_kcal_point == 0.0
    assert report.total_kcal_swing == 0.0
    assert report.kcal_band == (0, 0)
    assert report.items == []


# --- pipeline --------------------------------------------------------------


def test_build_meal_report_end_to_end():
    db = FakeDB({"chicken": CHICKEN, "olive": OIL})
    pass2 = Pass2Output(
        items=[_pass2_item()],
        added_from_notes=[_added_oil()],
        meal_confidence=0.82,
    )
    with ResolutionCache(":memory:") as cache:
        report = build_meal_report(pass2, db=db, cache=cache, swing_mode="linear")

    assert [i.source for i in report.items] == ["photo", "notes"]
    added = report.items[1]
    assert added.id == "added_1"          # AddedItem had no id; assigned by code
    assert added.match_confidence == 0.7  # carried from the DB match
    assert report.total_kcal_point == pytest.approx(368.9)


# --- cache persistence -----------------------------------------------------


def test_cache_persists_to_disk(tmp_path):
    path = tmp_path / "nested" / "nutrition.sqlite"
    resolved = ResolvedFood.model_validate(
        {"db_match": {"description": "x", "match_confidence": 0.5}, "per_g": {"kcal": 1.0}}
    )
    with ResolutionCache(path) as cache:
        cache.set("q", "grilled", resolved)
    assert path.exists()
    with ResolutionCache(path) as reopened:
        assert reopened.get("q", "grilled") == resolved
        assert reopened.get("q", None) is None  # state is part of the key


# --- client scoring + factory ---------------------------------------------


def test_match_score_exact_is_one():
    assert _match_score("olive oil", "olive oil") == 1.0
    assert _match_score("olive oil", "granola bar") < 0.5


def test_default_db_and_cache_from_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("USDA_FDC_API_KEY", "test-key")
    monkeypatch.setenv("CACHE_PATH", str(tmp_path / "c.sqlite"))
    get_settings.cache_clear()
    try:
        db, cache = default_db_and_cache()
        assert isinstance(db, USDAFoodDataCentral)
        assert isinstance(cache, ResolutionCache)
        cache.close()
    finally:
        get_settings.cache_clear()


def test_default_db_and_cache_requires_key(monkeypatch):
    # Empty env var overrides any value from a local .env file, so this holds with or without one.
    monkeypatch.setenv("USDA_FDC_API_KEY", "")
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="USDA_FDC_API_KEY"):
            default_db_and_cache()
    finally:
        get_settings.cache_clear()

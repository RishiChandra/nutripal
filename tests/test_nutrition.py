"""Tests for the Phase 1 deterministic nutrition layer.

Network is never touched: a ``FakeDB`` implements the ``NutritionDB`` protocol with fixed
per-100g nutrients, so the arithmetic (resolve -> scale -> aggregate -> report) is verified
against exact hand-computed numbers. The USDA client runs against ``httpx.MockTransport``
serving FDC-shaped JSON.
"""
from __future__ import annotations

import json
import sqlite3

import httpx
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
    enrich_estimate,
    match_score,
    resolve_food,
    scale_item,
)
from nutripal.nutrition.client import DEFAULT_DATA_TYPES, is_brand, per_100g
from nutripal.nutrition.matching import relevance
from nutripal.nutrition.types import FoodHit
from nutripal.schemas import Pass1Output, Pass2Output, Portion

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
        self.calls: list[tuple[str, str | None, str | None]] = []

    def search(
        self, query: str, *, prep: str | None = None, brand: str | None = None
    ) -> FoodHit | None:
        self.calls.append((query, prep, brand))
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
    assert db.calls == [("chicken breast grilled skinless", "grilled", None)]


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
    assert item.macro_swings["protein"] == pytest.approx(12.4)  # (190-150) * 0.31
    assert "kcal" not in item.macro_swings  # that one is kcal_swing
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


def test_aggregate_combines_each_nutrients_swing_like_the_calories():
    linear = aggregate(_two_items(), swing_mode="linear")
    quadrature = aggregate(_two_items(), swing_mode="quadrature")
    protein = [item.macro_swings.get("protein", 0.0) for item in linear.items]
    assert linear.total_macro_swings["protein"] == pytest.approx(sum(protein), abs=0.05)
    assert quadrature.total_macro_swings["protein"] == pytest.approx(
        sum(swing**2 for swing in protein) ** 0.5, abs=0.05
    )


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


def test_enrich_estimate_attaches_each_items_match_for_pass2():
    pass1 = Pass1Output.model_validate({
        "items": [
            {"id": "item_1", "name": "chicken", "state": "grilled", "db_query": "chicken breast",
             "brand": "Tyson", "portion": {"grams": 140, "grams_low": 110, "grams_high": 185},
             "recognition_confidence": 0.9, "portion_confidence": 0.7},
            {"id": "item_2", "name": "mystery", "state": "raw", "db_query": "unicorn steak",
             "portion": {"grams": 50, "grams_low": 30, "grams_high": 80},
             "recognition_confidence": 0.3, "portion_confidence": 0.3},
        ],
        "scene": {},
    })
    db = FakeDB({"chicken": CHICKEN.model_copy(update={"brand": "Tyson", "data_type": "Branded"})})
    with ResolutionCache(":memory:") as cache:
        estimate = enrich_estimate(pass1, db=db, cache=cache)
        build_meal_report(  # after Pass 2 the same items resolve from the cache
            Pass2Output.model_validate({
                "items": [_pass2_item(db_query="chicken breast", brand="Tyson")],
                "meal_confidence": 0.9,
            }),
            db=db,
            cache=cache,
        )
    first, second = (item["db_match"] for item in estimate["items"])
    assert first == {"description": CHICKEN.description, "match_confidence": CHICKEN.score,
                     "kcal_per_100g": 165, "brand": "Tyson"}
    assert second == {"description": NO_MATCH_DESCRIPTION, "match_confidence": 0.0,
                      "kcal_per_100g": None}
    assert estimate["items"][0]["db_query"] == "chicken breast"  # the estimate itself unchanged
    assert db.calls == [("chicken breast", "grilled", "Tyson"), ("unicorn steak", "raw", None)]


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


def test_cache_drops_entries_written_by_older_resolution_logic(tmp_path):
    path = tmp_path / "nutrition.sqlite"
    stale = ResolvedFood.model_validate(
        {"db_match": {"description": "Oil, corn, peanut, and olive", "match_confidence": 0.27}}
    )
    conn = sqlite3.connect(path)  # a pre-versioning file: user_version 0
    conn.execute("CREATE TABLE resolutions (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.execute(
        "INSERT INTO resolutions VALUES (?, ?)",
        (ResolutionCache._key("olive oil", None), stale.model_dump_json()),
    )
    conn.commit()
    conn.close()

    with ResolutionCache(path) as cache:
        assert cache.get("olive oil", None) is None
        cache.set("olive oil", None, stale)
    with ResolutionCache(path) as reopened:  # same version: entries survive
        assert reopened.get("olive oil", None) == stale


# --- USDA client (mocked HTTP) ---------------------------------------------


def _food(fdc_id, description, *, data_type="SR Legacy", nutrients=None, **fields):
    """One FDC search result; ``nutrients`` maps USDA nutrient numbers to per-100g values."""
    return {
        "fdcId": fdc_id,
        "description": description,
        "dataType": data_type,
        "foodNutrients": [
            {"nutrientNumber": number, "value": value}
            for number, value in (nutrients or {}).items()
        ],
        **fields,
    }


OIL_NUTRIENTS = {"208": 884, "203": 0, "205": 0, "204": 100}


def _usda(foods, requests=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return httpx.Response(200, json={"foods": foods})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return USDAFoodDataCentral("test-key", client=client)


def test_usda_client_ranks_candidates_instead_of_taking_the_first():
    requests = []
    db = _usda(
        [
            _food(1, "Oil, corn, peanut, and olive", nutrients=OIL_NUTRIENTS),
            _food(2, "Oil, olive, extra virgin", data_type="Foundation"),  # no energy: skipped
            _food(3, "Oil, olive, salad or cooking", nutrients=OIL_NUTRIENTS),
        ],
        requests,
    )
    hit = db.search("olive oil")

    assert hit.fdc_id == 3
    assert hit.per_100g == {"kcal": 884, "protein": 0, "carb": 0, "fat": 100}
    assert hit.score == round(match_score("olive oil", "Oil, olive, salad or cooking"), 3)

    (request,) = requests
    assert request.method == "POST"
    assert request.headers["X-Api-Key"] == "test-key"
    assert "test-key" not in str(request.url)  # never in URLs, logs or error messages
    body = json.loads(request.content)
    assert body == {"query": "olive oil", "dataType": DEFAULT_DATA_TYPES, "pageSize": 50}
    assert "Survey (FNDDS)" in DEFAULT_DATA_TYPES


def test_usda_client_uses_prep_to_rank_not_to_search():
    requests = []
    db = _usda(
        [
            _food(1, "Rice, white, long-grain, regular, raw, enriched", nutrients={"208": 365}),
            _food(2, "Rice, white, cooked, NS as to fat", nutrients={"208": 129}),
        ],
        requests,
    )
    hit = db.search("white rice", prep="steamed")
    assert hit.fdc_id == 2
    assert json.loads(requests[0].content)["query"] == "white rice"


def test_usda_client_counts_common_names():
    db = _usda(
        [
            _food(1, "Spaghetti sauce", nutrients={"208": 51}),
            _food(
                2,
                "Pasta, cooked, enriched, without added salt",
                nutrients={"208": 158},
                commonNames="macaroni product, spaghetti, elbow macaroni",
            ),
        ]
    )
    assert db.search("spaghetti", prep="boiled").fdc_id == 2


def test_usda_client_cuts_entries_that_dont_name_the_first_word():
    pool = [
        _food(1, "Pretzels, soft, from frozen, topped with cheese", nutrients={"208": 340}),
        _food(2, "Bagel", nutrients={"208": 264}),
    ]
    hit = _usda(pool).search("bagel, cheese topped", prep="baked")
    assert hit.fdc_id == 2
    assert hit.score == round(match_score("bagel, cheese topped", "Bagel", prep="baked"), 3)
    # In English order the first word may be a modifier, so the rule stays out of it.
    assert _usda(pool).search("cheese topped bagel", prep="baked").fdc_id == 1


def test_usda_client_skips_the_first_word_rule_when_no_entry_names_it():
    pool = [
        _food(1, "Beverages, carbonated, cola, regular", nutrients={"208": 37}),
        _food(2, "Soft drink, cola", nutrients={"208": 42}),
    ]
    plain = max(pool, key=lambda f: relevance("soda, cola", f["description"]))
    assert _usda(pool).search("soda, cola").fdc_id == plain["fdcId"]


def test_usda_client_prefers_a_plain_entry_to_a_chains_recipe_or_baby_food():
    # Live FDC results from 2026-12-27: Cracker Barrel's steak (0.60) beat the generic sirloin
    # (0.53), and baby food tied plain orange juice at 0.80 and won on FDC's order.
    steak = [
        _food(1, "CRACKER BARREL, grilled sirloin steak", nutrients={"208": 203}),
        _food(2, "Beef, steak, sirloin, NS as to fat eaten", data_type="Survey (FNDDS)",
              nutrients={"208": 239}),
    ]
    hit = _usda(steak).search("steak, sirloin, grilled", prep="grilled")
    assert hit.fdc_id == 2
    assert hit.score == round(
        match_score("steak, sirloin, grilled", steak[1]["description"], prep="grilled"), 3
    )
    juice = [
        _food(1, "Babyfood, juice, orange", nutrients={"208": 45}),
        _food(2, "Orange juice, 100%, NFS", data_type="Survey (FNDDS)", nutrients={"208": 47}),
    ]
    assert _usda(juice).search("orange juice").fdc_id == 2
    assert _usda(juice).search("juice, orange").fdc_id == 2


def test_usda_client_keeps_special_versions_when_nothing_plain_competes():
    pool = [
        _food(1, "DENNY'S, top sirloin steak", nutrients={"208": 182}),
        _food(2, "CRACKER BARREL, grilled sirloin steak", nutrients={"208": 203}),
    ]
    hit = _usda(pool).search("steak, sirloin, grilled", prep="grilled")
    assert hit.fdc_id == 2
    assert hit.score == round(
        match_score("steak, sirloin, grilled", pool[1]["description"], prep="grilled"), 3
    )


def test_usda_client_counts_the_items_brand_in_the_generic_search():
    # With no good Branded entry the search falls back to the generic data, where SR Legacy
    # keeps some chains' own dishes. The item's own chain is asked for there too.
    db = _usda_by_data_type(
        branded=[],
        generic=[
            _food(1, "McDONALD'S, french fries", nutrients={"208": 323}),
            _food(2, "Potato, french fries, NFS", data_type="Survey (FNDDS)",
                  nutrients={"208": 312}),
        ],
    )
    hit = db.search("french fries", prep="fried", brand="McDonald's")
    assert hit.fdc_id == 1
    assert hit.score == round(
        match_score("french fries", "McDONALD'S, french fries", prep="fried", brand="McDonald's"),
        3,
    )
    assert db.search("french fries", prep="fried").fdc_id == 2


def test_usda_client_retries_brief_outages_but_not_client_errors():
    answers = [httpx.Response(503), httpx.Response(429), None, httpx.Response(200, json={
        "foods": [_food(1, "Oil, olive, salad or cooking", nutrients=OIL_NUTRIENTS)]
    })]
    pauses = []

    def handler(request: httpx.Request) -> httpx.Response:
        answer = answers.pop(0)
        if answer is None:
            raise httpx.ConnectError("connection reset", request=request)
        return answer

    client = httpx.Client(transport=httpx.MockTransport(handler))
    db = USDAFoodDataCentral("k", client=client, retry_delays=(1, 3, 9), sleep=pauses.append)
    assert db.search("olive oil").fdc_id == 1
    assert pauses == [1, 3, 9]

    def always(status):
        client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status)))
        return USDAFoodDataCentral("k", client=client, retry_delays=(1, 3), sleep=pauses.append)

    pauses.clear()
    with pytest.raises(httpx.HTTPStatusError):
        always(503).search("olive oil")  # gives up after the last pause
    assert pauses == [1, 3]
    pauses.clear()
    with pytest.raises(httpx.HTTPStatusError):
        always(403).search("olive oil")  # a bad key won't get better
    assert pauses == []


def test_usda_client_returns_none_without_a_usable_match():
    assert _usda([]).search("olive oil") is None
    assert _usda([_food(1, "Granola bar", nutrients={"208": 471})]).search("olive oil") is None
    no_energy = _food(1, "Oil, olive, extra virgin", data_type="Foundation")
    assert _usda([no_energy]).search("olive oil") is None


def _usda_by_data_type(branded, generic, requests=None):
    """FDC mock that answers branded and generic searches from separate pools."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if requests is not None:
            requests.append(body)
        foods = branded if body["dataType"] == ["Branded"] else generic
        return httpx.Response(200, json={"foods": foods})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return USDAFoodDataCentral("test-key", client=client)


YOGURT = {"208": 73, "203": 8.0, "205": 9.3, "204": 0}


def test_usda_client_searches_the_brand_first_and_only_that_brand():
    requests = []
    db = _usda_by_data_type(
        branded=[
            # a perfect name from another brand never competes
            _food(1, "Greek yogurt, vanilla", data_type="Branded", nutrients=YOGURT,
                  brandOwner="Fage USA Dairy Industry, Inc."),
            _food(2, "Chobani Vanilla Blended Non- Fat Greek Yogurt", data_type="Branded",
                  nutrients=YOGURT, brandName="Chobani", brandOwner=""),
        ],
        generic=[_food(3, "Yogurt, Greek, vanilla", nutrients={"208": 95})],
        requests=requests,
    )
    hit = db.search("yogurt, greek, vanilla", brand="Chobani")

    assert hit.fdc_id == 2
    assert (hit.data_type, hit.brand) == ("Branded", "Chobani")
    assert hit.score >= 0.5
    assert requests == [  # good enough: the generic search never runs
        {"query": "Chobani yogurt, greek, vanilla", "dataType": ["Branded"], "pageSize": 50}
    ]


def test_usda_client_falls_back_to_generic_when_the_brand_matches_poorly():
    requests = []
    db = _usda_by_data_type(
        # Branded names are terse: "soft drink" isn't in "COCA-COLA, COLA".
        branded=[_food(1, "COCA-COLA, COLA", data_type="Branded", nutrients={"208": 39},
                       brandOwner="Coca-Cola USA Operations", brandName="COCA-COLA")],
        generic=[_food(2, "Soft drink, cola", data_type="Survey (FNDDS)", nutrients={"208": 37})],
        requests=requests,
    )
    hit = db.search("soft drink, cola", brand="Coca-Cola")

    assert hit.fdc_id == 2  # the generic entry names the food better
    assert hit.brand is None
    assert [r["dataType"] for r in requests] == [["Branded"], DEFAULT_DATA_TYPES]


def test_usda_client_keeps_a_weak_brand_match_when_generic_is_worse():
    db = _usda_by_data_type(
        branded=[_food(1, "CLIF BAR, CHOCOLATE ALMOND FUDGE", data_type="Branded",
                       nutrients={"208": 382}, brandOwner="Clif Bar and Company")],
        generic=[_food(2, "Candies, fudge, chocolate", nutrients={"208": 411})],
    )
    hit = db.search("energy bar, chocolate chip", brand="Clif")
    assert hit.fdc_id == 1  # wrong flavor, but closer than fudge candy
    assert hit.score < 0.5  # low enough for the gate to ask what exactly it was


def test_usda_client_does_not_read_capitalized_branded_names_as_unrequested_brands():
    db = _usda_by_data_type(
        branded=[_food(1, "DORITOS, TORTILLA CHIPS, NACHO CHEESE, NACHO CHEESE",
                       data_type="Branded", nutrients={"208": 500}, brandName="DORITOS")],
        generic=[],
    )
    assert db.search("tortilla chips, nacho cheese", brand="Doritos").score == 1.0


def test_usda_client_does_not_count_the_products_own_maker_as_extra_words():
    db = _usda_by_data_type(
        branded=[
            _food(1, "Cheerios Almond Oat Crunch Cereal", data_type="Branded",
                  nutrients={"208": 407}, brandName="Cheerios"),
            _food(2, "GENERAL MILLS, CHEERIOS, OAT CEREAL", data_type="Branded",
                  nutrients={"208": 357}, brandName="GENERAL MILLS",
                  brandOwner="General Mills, Inc."),
        ],
        generic=[_food(3, "Cereal, oat bunches", nutrients={"208": 392})],
    )
    hit = db.search("cereal, toasted oat", brand="Cheerios")
    assert hit.fdc_id == 2  # the original, not a flavor; "toasted" is still unmatched
    assert hit.score == round(2 / 3, 3)


def test_is_brand_ignores_case_punctuation_and_possessives():
    assert is_brand({"brandOwner": "Kellogg Company US"}, "Kellogg's")
    assert is_brand({"brandOwner": "The Coca-Cola Company-0049000000016"}, "Coca-Cola")
    assert is_brand({"description": "M&M'S MILK CHOCOLATE CANDIES"}, "M&M's")
    assert is_brand({"brandName": "Ben & Jerry's"}, "Ben and Jerry's") is False  # "and" != "&"
    assert not is_brand({"brandOwner": "Danone US, LLC", "description": "Oikos"}, "Chobani")
    assert not is_brand({"brandOwner": "Anything"}, "!!")


def test_resolve_keys_the_cache_on_brand_and_caches_misses():
    db = FakeDB({"yogurt": CHICKEN})
    with ResolutionCache(":memory:") as cache:
        branded = resolve_food("yogurt", None, brand="Chobani", db=db, cache=cache)
        generic = resolve_food("yogurt", None, db=db, cache=cache)
        resolve_food("yogurt", None, brand=" Chobani ", db=db, cache=cache)  # same brand
        resolve_food("unicorn steak", None, db=db, cache=cache)
        resolve_food("unicorn steak", None, db=db, cache=cache)  # a cached miss
    assert branded == generic  # the fake ignores brands; only the keys differ
    assert db.calls == [
        ("yogurt", None, "Chobani"),
        ("yogurt", None, None),
        ("unicorn steak", None, None),
    ]


def test_build_meal_report_passes_each_items_brand():
    db = FakeDB({"chicken": CHICKEN})
    pass2 = Pass2Output.model_validate(
        {"items": [_pass2_item(brand="Tyson")], "added_from_notes": [], "meal_confidence": 0.9}
    )
    build_meal_report(pass2, db=db)
    assert db.calls == [("chicken breast grilled skinless", "grilled", "Tyson")]


def test_per_100g_energy_fallbacks():
    # Foundation foods often report energy only as Atwater values; prefer the specific one.
    atwater = _food(1, "x", nutrients={"203": 22.5, "204": 1.9, "205": 0, "957": 120, "958": 112})
    assert per_100g(atwater)["kcal"] == 112
    # With no energy at all, fall back to 4/4/9 kcal per gram of protein/carb/fat.
    assert per_100g(_food(2, "x", nutrients={"203": 10, "205": 20, "204": 5}))["kcal"] == 165
    # Partial macros: energy stays unknown rather than guessed.
    assert "kcal" not in per_100g(_food(3, "x", nutrients={"203": 10}))


# --- factory ---------------------------------------------------------------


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

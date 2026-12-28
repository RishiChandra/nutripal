"""Tests for the DB match score, using real FoodData Central descriptions. No network."""
from __future__ import annotations

import pytest

from nutripal.nutrition.matching import (
    leading_food,
    match_score,
    names_food_first,
    relevance,
    special_version,
)


def best(query: str, descriptions: list[str], prep: str | None = None) -> str:
    """The description ranked first; ties keep list order, as the client keeps FDC's order."""
    scored = [(relevance(query, d, prep=prep), -i, d) for i, d in enumerate(descriptions)]
    return max(scored)[2]


def test_exact_match_ignores_plurals_case_and_word_order():
    assert match_score("fortune cookie", "Cookies, fortune", prep="baked") == 1.0
    assert match_score("olive oil", "Olive oil") == 1.0


def test_olive_oil_beats_blends_and_mixtures():
    # FDC's live order for "olive oil" put the corn/peanut blend above the real thing.
    candidates = [
        "Oil, corn, peanut, and olive",
        "Mayonnaise, reduced fat, with olive oil",
        "Oil, olive, salad or cooking",
    ]
    assert best("olive oil", candidates) == "Oil, olive, salad or cooking"
    assert match_score("olive oil", "Oil, corn, peanut, and olive") < 0.7


def test_wrong_foods_score_low():
    # The first hits the old resolver returned for these two queries.
    assert match_score(
        "gingerbread cookie iced", "Cookie, chocolate, with icing or coating", prep="baked, iced"
    ) < 0.3
    assert match_score(
        "gingerbread man cookie", "HUNGRY MAN, Salisbury Steak With Gravy, frozen, unprepared"
    ) < 0.2


def test_usda_qualifiers_and_boilerplate_cost_little():
    description = (
        "Chicken, broiler or fryers, breast, skinless, boneless, meat only, cooked, grilled"
    )
    assert match_score(
        "chicken breast grilled skinless", description, prep="grilled, skinless"
    ) >= 0.9


def test_raw_entry_for_cooked_food_is_penalized():
    raw = "Rice, white, long-grain, regular, raw, enriched"
    cooked = "Rice, white, cooked, NS as to fat"
    assert best("white rice", [raw, cooked], prep="steamed") == cooked
    assert match_score("white rice", raw, prep="steamed") < 0.6


def test_unrequested_frying_is_penalized():
    fried = "Fried broccoli"
    boiled = "Broccoli, cooked, boiled, drained, without salt"
    assert best("broccoli", [fried, boiled], prep="steamed") == boiled
    assert best("broccoli", [fried, "Broccoli, raw"]) == "Broccoli, raw"


def test_absent_things_do_not_count_as_extras():
    assert match_score("butter", "Butter, without salt") == 1.0
    assert match_score("white rice cooked", "Rice, white, cooked, NS as to fat") == 1.0


def test_common_names_count_as_the_food():
    pasta = relevance(
        "spaghetti",
        "Pasta, cooked, enriched, without added salt",
        prep="boiled",
        common_names="macaroni product, spaghetti, elbow macaroni, penne",
    )
    assert pasta >= 0.9
    assert pasta > relevance("spaghetti", "Spaghetti sauce", prep="boiled")


def test_synonyms_must_be_named_in_full():
    # "pizza sauce" is listed under "Spaghetti sauce"; a pizza query must not match it.
    assert relevance(
        "pizza slice", "Spaghetti sauce", additional_descriptions="spaghetti sauce, NFS;pizza sauce"
    ) == 0.0


def test_additional_descriptions_count_half():
    plain = relevance("gingerbread man cookie", "Cookie, molasses")
    described = relevance(
        "gingerbread man cookie",
        "Cookie, molasses",
        additional_descriptions="gingerbread man;hermits;Little Debbie Ginger Cookies",
    )
    assert plain < described < 0.7


def test_unrequested_brands_are_penalized():
    candidates = ["APPLEBEE'S, french fries", "Potato, french fries, NFS"]
    assert best("french fries", candidates, prep="fried") == "Potato, french fries, NFS"
    assert match_score("mcdonalds french fries", "McDONALD'S, french fries") == 1.0
    assert match_score("butter", "Butter, USDA's commodity") > 0.9  # USDA is not a brand
    bbq = "Chicken, broiler, rotisserie, BBQ, wing, meat and skin"  # nor is BBQ
    assert relevance("chicken wing", bbq) == relevance("chicken wing", bbq.lower())


def test_shape_words_are_ignored():
    salmon = "Fish, salmon, baked or broiled"
    assert best("salmon fillet", ["Vegetarian fillets", salmon], prep="baked") == salmon
    assert match_score("salmon fillet", salmon, prep="baked") == 1.0
    assert match_score("half and half", "Cream, half and half") > 0.5  # not all shape words


def test_an_entry_for_the_with_part_is_a_different_food():
    # FDC's candidates for the Nutrition5k pilot's caesar salad: the dressing scored 0.97 and
    # put 542 kcal/100 g on a salad.
    caesar = [
        "Salad dressing, caesar dressing, regular",
        "Caesar dressing",
        "Caesar salad, with romaine, no dressing",
    ]
    assert best("caesar salad with dressing", caesar, prep="raw, dressed") == caesar[2]
    assert match_score("caesar salad with dressing", caesar[0], prep="raw, dressed") < 0.5
    spaghetti = ["Spaghetti sauce", "Spaghetti with meat sauce, frozen entree"]
    assert best("spaghetti with marinara sauce", spaghetti, prep="boiled") == spaghetti[1]
    potato = ["Potato skins, NFS", "Potato, roasted, NFS"]
    assert best("potato roasted with skin", potato, prep="roasted") == potato[1]
    # Without a "with", a dressing is still the right match for a dressing.
    assert match_score("caesar dressing", "Caesar dressing") == 1.0


def test_an_entry_for_a_compound_modifier_is_a_different_food():
    # "Cherries, raw" tied "Tomatoes, raw" for the pilot's cherry tomatoes and won on FDC's order.
    cherry = ["Cherries, raw", "Tomatoes, raw"]
    assert best("cherry tomatoes raw", cherry, prep="raw, whole") == "Tomatoes, raw"
    assert best("grape tomatoes", ["Grapes, raw", "Tomatoes, grape, raw"]) == "Tomatoes, grape, raw"
    egg = ["Egg, whole, raw, fresh", "Egg, white, raw, fresh"]
    assert best("egg whites", egg) == "Egg, white, raw, fresh"
    assert match_score("egg whites", "Egg, white, raw, fresh") > 0.9
    # Only a plural food noun makes a compound: not a shape word, not across "and".
    assert match_score("apple slices", "Apple, raw") > 0.9
    assert match_score("chicken and potatoes", "Chicken, roasted") == relevance(
        "chicken potato", "Chicken, roasted"
    )


def test_an_entry_for_part_of_the_food_is_a_different_food():
    # FNDDS's "Topping from cheese pizza" beat every pizza at 0.8: it has both query words
    # and only one extra, while real pizzas also name their crust.
    pizza = ["Topping from cheese pizza", "Pizza, cheese, stuffed crust"]
    assert best("pizza, cheese", pizza, prep="baked") == pizza[1]
    assert best("cheese pizza", pizza, prep="baked") == pizza[1]  # in either word order
    assert match_score("pizza, cheese", pizza[0], prep="baked") < 0.5
    # Asked for the part itself, it is the right entry.
    assert best("pizza topping", pizza) == pizza[0]
    # "from" in a later phrase only says how the food was made.
    assert relevance("orange juice", "Orange juice, from concentrate") == relevance(
        "orange juice", "Orange juice, concentrate"
    )


@pytest.mark.parametrize(
    ("query", "description", "brand", "special"),
    [
        ("steak, sirloin, grilled", "CRACKER BARREL, grilled sirloin steak", None, True),
        ("steak, sirloin", "T.G.I. FRIDAY'S, classic sirloin steak (10 oz)", None, True),
        ("pizza, pepperoni", 'PIZZA HUT 12" Pepperoni Pizza, Pan Crust', None, True),
        ("pizza, pepperoni", 'PIZZA HUT 12" Pepperoni Pizza, Pan Crust', "Pizza Hut", False),
        ("chicken mcnuggets", "McDONALD'S, Chicken McNUGGETS", None, False),  # its product
        # The food first, the brand after: kefir that one brand makes, not a chain's recipe.
        ("kefir, strawberry", "Kefir, lowfat, strawberry, LIFEWAY", None, False),
        ("yogurt, greek, plain", "Yogurt, Greek, 2% fat, mango, CHOBANI", None, False),
        ("orange juice", "Babyfood, juice, orange", None, True),
        ("juice, grape", "Baby Toddler juice, grape", None, True),
        ("formula", "Infant formula, NFS", None, True),
        ("babyfood, applesauce", "Babyfood, fruit, applesauce, strained", None, False),  # asked
        ("baby food, applesauce", "Babyfood, fruit, applesauce, strained", None, False),
        ("steak, sirloin", "APPLEBEE'S, 9 oz house sirloin steak", "Applebee's", False),
        ("spinach, raw", "Spinach, baby", None, False),  # baby spinach is ordinary spinach
        ("pancakes", "Pancakes, NFS", None, False),
        ("butter", "USDA Commodity, butter", None, False),
    ],
)
def test_special_version(query, description, brand, special):
    assert special_version(query, description, brand=brand) is special


def test_no_overlap_or_empty_query_scores_zero():
    assert match_score("olive oil", "Granola bar") == 0.0
    assert match_score("", "Olive oil") == 0.0


# --- the first-word rule ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "food"),
    [
        ("bagel, cheese topped", "bagel"),
        ("tomatoes, cherry", "tomato"),  # stemmed
        ("banana", "banana"),  # a single word is in any order
        ("salad, caesar, with dressing", "salad"),
        ("slice, pizza, pepperoni", "pizza"),  # a shape is never the food
        ("cheese bagel", None),  # English order: the first word may be a modifier
        ("cherry tomatoes", None),
        ("caesar salad with dressing", None),  # "with" before any comma
        ("", None),
    ],
)
def test_leading_food_reads_only_queries_in_usda_order(query, food):
    assert leading_food(query) == food


@pytest.mark.parametrize(
    ("description", "food", "synonyms", "named"),
    [
        ("Bagel, with raisins", "bagel", "", True),
        ("Nuts, almonds, whole, raw", "almond", "", True),  # after a category
        ("Beverages, coffee, brewed", "coffee", "", True),
        ("Olive oil", "oil", "", True),  # anywhere in the first phrase
        ("Pasta, cooked, enriched", "spaghetti", "macaroni product, spaghetti", True),
        ("Pretzels, soft, from frozen, topped with cheese", "bagel", "", False),
        ("Spaghetti with tomato sauce", "tomato", "", False),  # the "with" part
        ("Cherries, sweet, raw", "tomato", "", False),
        ("Ice cream, coffee, light", "cream", "", True),
        ("Bread, white, toasted, banana nut", "banana", "", False),  # third phrase
    ],
)
def test_names_food_first(description, food, synonyms, named):
    assert names_food_first(description, food, common_names=synonyms) is named

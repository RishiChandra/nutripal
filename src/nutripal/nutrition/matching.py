"""How well does a nutrition-DB entry match the model's ``db_query``? A 0-1 score.

The score becomes ``match_confidence`` downstream: high means the entry's calories per gram
can be trusted, low means the food's identity is in doubt and the Pass-3 gate may ask about it.
It is token overlap, adjusted for how USDA describes foods
(e.g. "Chicken, broilers or fryers, breast, skinless, boneless, meat only, cooked, grilled"):

- coverage: the share of the query's words the entry contains. FoodData Central's synonym
  fields count too: ``commonNames`` (SR Legacy lists "spaghetti" under "Pasta, cooked") in full,
  ``additionalDescriptions`` (FNDDS lists "gingerbread man" under "Cookie, molasses") at half
  weight, because they name kinds the code covers rather than true aliases.
- extras: each word the entry has that the query didn't ask for costs something, e.g.
  "chocolate" in a gingerbread search or "corn, peanut" in an olive-oil search. Descriptive
  qualifiers such as "boneless" or "enriched" cost much less.
- preparation: a raw-vs-cooked mismatch, or frying/breading nobody asked for, cuts the score,
  because those change calories per gram the most. Matching the item's ``state`` adds a little.
- brands: restaurant and brand names nobody asked for (SR Legacy has many) cut it slightly. A
  brand the item was given (read off its package) is asked for: its words are neither extras nor
  needed for coverage, since ``db_query`` itself leaves the brand out.
- special versions: an entry named for a chain or brand before the food ("CRACKER BARREL,
  grilled sirloin steak" is that chain's own dish) or made for babies ("Babyfood, juice,
  orange") can tie or beat the plain entry for the same food. :func:`special_version` spots
  them, and the client cuts them, but only when a plain entry competes in the same results. An
  entry that names the food first and the brand after ("Kefir, lowfat, strawberry, LIFEWAY")
  is that food, analyzed from one brand's product: only the brand cut above applies.
- the food itself: USDA names the food first, so an entry's first phrase says what it is
  ("Salad dressing, caesar dressing" is a dressing). An entry for a different food than the
  query's has its score cut hard. It may be:
  - the query's "with" part ("caesar salad with dressing"), or what the query says the food is
    without ("salad, tossed, without dressing");
  - the first noun of a plural compound whose second noun it lacks ("Cherries, raw" for
    "cherry tomatoes"), or a plural compound made from the query's food ("Snacks, bagel chips"
    for "bagel, plain"): such a compound names its second noun;
  - a part of the food: "Topping from cheese pizza" for a cheese pizza, or the skin or fat that
    SR Legacy lists on its own ("Chicken, skin (drumsticks and thighs)", "Pork, fresh,
    separable fat") for the meat as eaten ("meat and skin", "separable lean and fat"), unless
    the query asks for that part ("chicken skin").
- the first word: Pass 1 writes ``db_query`` in USDA order too ("bagel, cheese topped"), so its
  first word is the food. :func:`leading_food` reads it and :func:`names_food_first` checks an
  entry for it; the client cuts entries that fail ("Pretzels, soft, topped with cheese"), but
  only when another entry in the same results passes. That rule, like the special-version cut,
  needs the whole result list, so it lives in the client, not in :func:`relevance`.

Everything here is pure string work: no I/O, no model, no nutrient values.
"""
from __future__ import annotations

import re

CONTENT_EXTRA_COST = 0.25  # per unrequested content word, e.g. "chocolate"
QUALIFIER_EXTRA_COST = 0.03  # per unrequested qualifier, e.g. "boneless", "enriched"
DESCRIPTOR_WEIGHT = 0.5  # a query word matched only through additionalDescriptions
STATE_MATCH_BONUS = 0.05  # per preparation word from ``state`` the entry also has
RAW_COOKED_CONFLICT = 0.6  # asked for cooked, got raw (or the reverse)
UNREQUESTED_FAT = 0.75  # fried/breaded/battered when the query didn't say so
UNREQUESTED_BRAND = 0.9  # e.g. "APPLEBEE'S, french fries" for "french fries"
ACCOMPANIMENT = 0.4  # the "with" part: "Salad dressing" for "caesar salad with dressing"
COMPOUND_MODIFIER = 0.4  # "Cherries, raw" for "cherry tomatoes", "bagel chips" for "bagel"
PART_OF = 0.4  # "Topping from cheese pizza" for "pizza, cheese", "Pork, separable fat" for pork
EXCLUDED = 0.4  # what the query is without: "Salad dressing" for "salad, without dressing"
FIRST_WORD_MISMATCH = 0.5  # "Pretzels, soft, topped with cheese" for "bagel, cheese topped"
SPECIAL_VERSION = 0.7  # "CRACKER BARREL, grilled sirloin steak", when a plain entry competes

_STOPWORDS = frozenset(
    {"a", "an", "and", "or", "of", "the", "with", "in", "on", "to", "for", "from", "as", "by",
     "at", "nfs", "ns"}
)
# Clauses naming what the food does NOT have ("NS as to fat", "without salt", "skin not
# eaten") and SR Legacy boilerplate ("broilers or fryers", "meat only") are dropped before
# matching, so they never count as words the food has.
_IGNORED = re.compile(
    r"\bns as to\b[^,;]*|\b(?:without|no|not)\b[^,;]*|\bbroilers? or fryers?\b|\bmeat only\b"
)
_NON_WORD = re.compile(r"[^a-z0-9]+")
_PHRASE_BREAK = re.compile(r"[;,]|\bor\b")
_BRAND = re.compile(r"[A-Za-z']*[A-Z]{3,}[A-Za-z']*")  # SR Legacy writes brands in capitals
_NOT_BRANDS = frozenset({"NFS", "NS", "USDA", "BBQ"})
_WITH = re.compile(r"\bwith\b")
_FROM = re.compile(r"\bfrom\b")
_COORDINATION = re.compile(r"[,/&]|\band\b|\bor\b")
_ABSENT = re.compile(r"\b(?:without|no|not)\b([^,;]*)")  # the absent things _IGNORED drops
_PARENTHETICAL = re.compile(r"\([^)]*\)")


def _stem(word: str) -> str:
    """Crude singular form, so "cookies"/"cookie", "berries"/"berry", "fries"/"fried" agree."""
    if len(word) > 4 and word.endswith(("ies", "ied")):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("ie"):
        return word[:-2] + "y"
    if len(word) > 4 and word.endswith("oes"):
        return word[:-2]
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _words(text: str | None) -> list[str]:
    """Normalized content words, in order."""
    text = _IGNORED.sub(" ", (text or "").lower())
    return [_stem(w) for w in _NON_WORD.split(text) if len(w) > 1 and w not in _STOPWORDS]


def words(text: str | None) -> list[str]:
    """The words the matcher compares: lowercased, singular, without stopwords or absent things."""
    return _words(text)


def _vocab(*words: str) -> frozenset[str]:
    return frozenset(_stem(w) for w in words)


# Unrequested, these barely change what the food is.
QUALIFIERS = _vocab(
    "added", "all", "boneless", "broiler", "commercial", "commercially", "commodity", "cooking",
    "drained", "enriched", "fat", "fish", "fluid", "fresh", "frozen", "fryer", "grain", "heat",
    "home", "homemade", "includes", "ingredient", "lean", "liquids", "long", "low", "made",
    "mature", "medium", "moist", "nuts", "only", "plain", "prepared", "purchased", "ready",
    "reduced", "regular", "retail", "salt", "salted", "seeds", "separable", "serve", "short",
    "skinless", "sodium", "solids", "style", "trimmed", "type", "unenriched", "unsalted",
    "usda", "varieties", "whole",
)
# Shape and serving words say nothing about composition, so the query's are ignored.
SHAPES = _vocab(
    "bowl", "chunk", "cube", "cubed", "cup", "filet", "fillet", "half", "halves", "handful",
    "large", "mini", "piece", "plate", "portion", "scoop", "serving", "side", "slice", "sliced",
    "small", "stick", "strip", "wedge",
)
COOKED = _vocab(
    "baked", "barbecued", "bbq", "boiled", "braised", "broiled", "canned", "cooked", "fried",
    "grilled", "heated", "microwaved", "poached", "roasted", "sauteed", "scrambled", "simmered",
    "steamed", "stewed", "toasted",
)
RAW = _vocab("raw", "uncooked", "dry")
FATTY = _vocab("battered", "batter", "breaded", "crispy", "fried", "fritter", "tempura")
# Food made for babies: SR Legacy's "Babyfood, ...", FNDDS's "Baby Toddler ...", "Infant
# formula". Not "baby" alone: "Spinach, baby" and baby carrots are ordinary food.
FOR_BABIES = _vocab("babyfood", "infant", "toddler")
_ASKS_FOR_BABIES = FOR_BABIES | _vocab("baby")  # a query for "baby food, applesauce"
# Parts SR Legacy lists apart from the food as eaten ("Pork, fresh, separable fat", "Chicken,
# skin (drumsticks and thighs)"), and the words it marks one with ("composite of separable fat").
PARTS = _vocab("fat", "skin")
_PART_MARKS = frozenset({"separable", "rendered", "composite", "of"})
_GENERIC_COOKED = _stem("cooked")
_PLAUSIBLE_UNASKED = COOKED | {_stem("raw")}  # cheap when the query says nothing about prep
_NOT_FOOD_NOUNS = QUALIFIERS | SHAPES | COOKED | RAW


def _head(description: str) -> str | None:
    """The food an entry is: the last word of its first phrase, before any "with".

    "Salad dressing, caesar" -> "dressing"; "Spaghetti with tomato sauce" -> "spaghetti".
    None for names joined by "and"/"or" ("Rice and beans"), which have no single head.
    """
    first = _WITH.split(description.split(",", 1)[0].lower(), maxsplit=1)[0]
    if _COORDINATION.search(first):
        return None
    names = _words(first)
    return names[-1] if names else None


def _part_of(description: str) -> tuple[set[str], set[str]] | None:
    """(part, whole) for an entry named after part of a food, as FNDDS writes it: "Topping from
    cheese pizza" -> ({"topping"}, {"cheese", "pizza"}). None unless its first phrase reads
    "X from Y"; later phrases ("Orange juice, 100%, from concentrate") only describe the food.
    """
    piece, *whole = _FROM.split(description.split(",", 1)[0].lower(), maxsplit=1)
    if not whole:
        return None
    piece_words, whole_words = set(_words(piece)), set(_words(whole[0]))
    return (piece_words, whole_words) if piece_words and whole_words else None


def _listed_part(text: str | None) -> str | None:
    """The part a later phrase names on its own, the way SR Legacy lists a food's skin or fat
    apart from it: "fat" for "Pork, fresh, separable fat, cooked", "skin" for "Chicken, skin
    (drumsticks and thighs), raw" or "Chicken, broilers or fryers, skin only, roasted".

    None when the part comes with the food ("meat and skin", "separable lean and fat", "with
    skin", "skin not eaten", "skin-on") or measures it ("reduced fat", "2% fat"). The first
    phrase is the food's own name: "Animal fat, bacon grease" is a fat in its own right.
    """
    for phrase in _PARENTHETICAL.sub(" ", (text or "").lower()).split(",")[1:]:
        phrase = _FROM.split(_WITH.split(phrase, maxsplit=1)[0], maxsplit=1)[0]  # "skin from"
        tokens = [token for token in _NON_WORD.split(phrase) if token]
        while tokens and tokens[-1] == "only":
            tokens.pop()
        if tokens and _stem(tokens[-1]) in PARTS and set(tokens[:-1]) <= _PART_MARKS:
            return _stem(tokens[-1])
    return None


def _absent(query: str) -> set[str]:
    """What the query says the food is without: {"dressing"} for "salad, without dressing"."""
    return {word for clause in _ABSENT.findall(query.lower()) for word in _words(clause)}


def _compounds(text: str) -> list[tuple[str, str]]:
    """(modifier, head) pairs of adjacent words where the second is plural: "cherry tomatoes".

    English puts the plural on a compound's head noun, so the first word only describes it.
    Pairs never span "and"/"or"/commas, and shape or preparation words are not heads.
    """
    pairs = []
    for chunk in _COORDINATION.split(_IGNORED.sub(" ", text.lower())):
        tokens = [w for w in _NON_WORD.split(chunk) if len(w) > 1 and w not in _STOPWORDS]
        for first, second in zip(tokens, tokens[1:], strict=False):
            head = _stem(second)
            if head != second and second.endswith("s") and head not in _NOT_FOOD_NOUNS:
                pairs.append((_stem(first), head))
    return pairs


def _phrases(field: str | None) -> list[set[str]]:
    """Split an FDC synonym field into phrases: ';'/',' separate entries, 'or' alternatives."""
    return [words for part in _PHRASE_BREAK.split(field or "") if (words := set(_words(part)))]


# Company boilerplate in brand owners: "The Coca-Cola Company" names the same brand as
# "Coca-Cola".
_COMPANY = frozenset(
    {"inc", "incorporated", "llc", "ltd", "co", "corp", "corporation", "company", "the", "usa"}
)


def brand_words(brand: str | None) -> set[str]:
    """A brand's identifying words: "Ben & Jerry's" -> {"ben", "jerry"}."""
    return {word for word in _words(brand) if word not in _COMPANY}


def _brands(description: str) -> set[str]:
    names = (re.sub(r"'s$", "", name, flags=re.IGNORECASE) for name in _BRAND.findall(description))
    return {word for name in names if name not in _NOT_BRANDS for word in _words(name)}


def _named_for_brand(description: str) -> bool:
    """Does the entry name a brand before the food, as SR Legacy names chains' own dishes
    ("CRACKER BARREL, grilled sirloin steak", "T.G.I. FRIDAY'S, classic sirloin steak")?"""
    first = _BRAND.search(description)
    if first is None or re.search(r"[a-z,]", description[: first.start()]):
        return False
    return re.sub(r"'s$", "", first.group(), flags=re.IGNORECASE) not in _NOT_BRANDS


def special_version(query: str, description: str, *, brand: str | None = None) -> bool:
    """Is the entry one chain's or brand's own version of a food ("CRACKER BARREL, grilled
    sirloin steak") or food made for babies ("Babyfood, juice, orange"), when neither the query
    nor the item's brand asks for it?

    Naming a word the entry has only in capitals asks for it: "chicken mcnuggets" asks for
    "McDONALD'S, Chicken McNUGGETS". A food word in a chain's name does not: "pizza" doesn't
    ask for "PIZZA HUT 12" Pepperoni Pizza". Such an entry can be right, but rarely for an item
    with no brand, so the client cuts it by ``SPECIAL_VERSION`` when a plain entry competes.
    """
    asked = set(_words(query)) | brand_words(brand)
    words = set(_words(description))
    if words & FOR_BABIES and not asked & _ASKS_FOR_BABIES:
        return True
    own = _brands(description) - set(_words(_BRAND.sub(" ", description)))
    return _named_for_brand(description) and not asked & own


def leading_food(query: str) -> str | None:
    """The food a ``db_query`` in USDA order names first: "bagel, cheese topped" -> "bagel".

    None unless the query is in that order: a comma before any "with", or a single word. In
    English order ("cheese bagel", "cherry tomatoes") the first word is often a modifier.
    """
    text = (query or "").lower()
    comma, accompaniment = text.find(","), _WITH.search(text)
    in_order = comma != -1 and (accompaniment is None or comma < accompaniment.start())
    if not in_order and len(_words(text)) != 1:
        return None
    for phrase in _WITH.split(text, maxsplit=1)[0].split(","):
        names = [w for w in _words(phrase) if w not in SHAPES]  # "slice, pizza" is a pizza
        if names:
            return names[0]
    return None


def names_food_first(
    description: str, food: str, *, common_names: str = "", additional_descriptions: str = ""
) -> bool:
    """Does an entry name ``food`` up front? In its first phrase, in the phrase after a category
    ("Beverages, coffee", "Nuts, almonds"), or as one of its FDC synonyms ("spaghetti" for
    "Pasta, cooked"). The part after "with" doesn't count: "Spaghetti with tomato sauce" is
    not a tomato.
    """
    leading = description.lower().split(",", 2)[:2]
    if any(food in _words(_WITH.split(phrase, maxsplit=1)[0]) for phrase in leading):
        return True
    return any(food in phrase for phrase in _phrases(f"{common_names};{additional_descriptions}"))


def relevance(
    query: str,
    description: str,
    *,
    prep: str | None = None,
    brand: str | None = None,
    common_names: str = "",
    additional_descriptions: str = "",
) -> float:
    """Ranking score for one candidate. Usually 0-1; a little above 1 when an exact match also
    matches the preparation, so equal matches still sort by preparation. ``match_score`` clamps.
    """
    core = set(_words(query))
    if core - SHAPES:
        core -= SHAPES  # "salmon fillet" -> salmon, but "half and half" stays whole
    if not core:
        return 0.0
    branded = brand_words(brand) - core
    asked = core | set(_words(prep)) | branded
    state = asked - core - branded
    entry = _words(description)
    have = set(entry)

    # A synonym counts only when the query names it in full ("spaghetti", not "pizza" for
    # "pizza sauce").
    direct = core & have
    named = {w for p in _phrases(common_names) if p <= asked for w in p & core} - direct
    described = {
        w for p in _phrases(additional_descriptions) if p <= asked for w in p & core
    } - direct - named
    coverage = (len(direct) + len(named) + DESCRIPTOR_WEIGHT * len(described)) / len(core)

    extras = have - asked
    if named and entry:
        extras.discard(entry[0])  # the DB's own name for what the query called by a common name
    asked_cooked, asked_raw = bool(asked & COOKED), bool(asked & RAW)
    if asked_cooked:
        extras.discard(_GENERIC_COOKED)  # "cooked" fits any cooking method
        if have & asked & COOKED:
            extras -= COOKED  # alternatives, as in "baked or broiled" when "baked" was asked
    silent_on_prep = not (asked_cooked or asked_raw)
    cost = sum(
        QUALIFIER_EXTRA_COST
        if word in QUALIFIERS or word in SHAPES or (silent_on_prep and word in _PLAUSIBLE_UNASKED)
        else CONTENT_EXTRA_COST
        for word in extras
    )
    score = (coverage + STATE_MATCH_BONUS * len(state & have)) / (1 + cost)

    have_cooked, have_raw = bool(have & COOKED), bool(have & RAW)
    if (asked_cooked and not asked_raw and have_raw and not have_cooked) or (
        asked_raw and not asked_cooked and have_cooked and not have_raw
    ):
        score *= RAW_COOKED_CONFLICT
    if (have & FATTY) - asked:
        score *= UNREQUESTED_FAT
    if _brands(description) - asked:
        score *= UNREQUESTED_BRAND

    head = _head(description)
    if head is not None:
        main, *side = _WITH.split((query or "").lower(), maxsplit=1)
        if side and head in set(_words(side[0])) - set(_words(main)):
            score *= ACCOMPANIMENT
        if any(head == first and second not in have for first, second in _compounds(main)):
            score *= COMPOUND_MODIFIER
        if head in _absent(query) - core:
            score *= EXCLUDED
    # The compound rule the other way round: "Snacks, bagel chips" names chips made from the
    # query's food, as "cherry tomatoes" names tomatoes.
    lead = leading_food(query)
    if lead is not None and any(
        first == lead and second not in asked
        for phrase in description.lower().split(",", 2)[:2]
        for first, second in _compounds(_WITH.split(phrase, maxsplit=1)[0])
    ):
        score *= COMPOUND_MODIFIER
    part = _part_of(description)
    if part is not None and core & part[1] and not core & part[0]:
        score *= PART_OF
    # Skin or fat that SR Legacy lists on its own is a part, unless the query asks for it in a
    # later phrase ("chicken, skin") or as its food ("chicken skin", "pork fat").
    listed = _listed_part(description)
    if listed is not None and listed not in {_listed_part(query), _head(query or "")}:
        score *= PART_OF
    return score


def match_score(
    query: str,
    description: str,
    *,
    prep: str | None = None,
    brand: str | None = None,
    common_names: str = "",
    additional_descriptions: str = "",
) -> float:
    """0-1 confidence that ``description`` is the food ``query`` (prepared as ``prep``) names."""
    return min(
        1.0,
        relevance(
            query,
            description,
            prep=prep,
            brand=brand,
            common_names=common_names,
            additional_descriptions=additional_descriptions,
        ),
    )

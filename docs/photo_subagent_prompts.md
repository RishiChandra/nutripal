# Nutri Pal — Photo Subagent Prompts

Three prompts for one multimodal model, run in sequence. Deterministic code sits
**between** the passes (nutrition-DB lookup, gram-scaling, threshold math) — keep that
out of the model.

```mermaid
flowchart TD
    P[/"Photos · primary input"/]:::in
    T[/"User notes · optional"/]:::sec

    P --> A["Pass 1 · Blind vision<br/>items, gram range, confidence"]:::llm
    A --> B["code · Resolve + enrich<br/>DB match to kcal_per_g, macro density"]:::code
    B --> C["Pass 2 · Reconcile with notes<br/>adjust grams, confidence"]:::llm
    T -.-> C
    C --> D["code · Rescale + aggregate<br/>kcal_swing per item, totals, band"]:::code
    D --> E{"code · Gate<br/>swing within tolerance?<br/>identity and DB match sure?"}:::code
    E -->|"yes"| R[/"Report · items, macros,<br/>confidence, calorie range"/]:::out
    E -->|"no"| W["Pass 3 · Word the questions<br/>the gate chose"]:::llm
    W --> Q["Ask user · one-breath voice questions"]:::ask
    Q -.->|"answer"| C

    classDef in fill:#e8f0ff,stroke:#3b7bf6,color:#12294d;
    classDef sec fill:#eef1f5,stroke:#aab4c2,color:#3a424f,stroke-dasharray:4 3;
    classDef llm fill:#eef7ff,stroke:#3b82c4,color:#0f2b40;
    classDef code fill:#f5f0ff,stroke:#8b5cf6,color:#2e1d55;
    classDef out fill:#e7f9f4,stroke:#12a594,color:#0a3d36;
    classDef ask fill:#fff3e6,stroke:#f5a524,color:#5a3d0a;
```

_Blue = the one multimodal model (three prompts). Purple = deterministic code between the passes. The user's answer loops back into Pass 2, never Pass 1._

Confidence is expressed two ways on purpose: a `0–1` number **and** a `grams_low/high`
range. The range is the honest signal for portion uncertainty; the number is for quick gating.

---

## Pass 1 — Blind Vision Extraction

**Model input:** the photo(s) only, each after a `Photo 1:`, `Photo 2:`, ... label. Do **not**
include the user's notes here — the point of this pass is an estimate uncontaminated by text
anchoring.

Revised 2026-12-27 after the Nutrition5k pilot (`docs/benchmark_nutrition5k.md`, "Suggested
Pass 1 changes"): ranges are 80% intervals, portion confidence has its own scale tied to the
range, the example shows three contrasting items instead of one (its 0.5 / -21% +32% had become
the default), packing guidance and household anchors were added, no plate size is assumed,
`db_query` names the main food first, a `brand` field was added, and there is guidance for
several photos. The runtime copy in `src/nutripal/model/prompts.py` appends the output schema
to the system prompt; a test checks the two copies match.

### System

```
You are a nutrition vision analyst for Nutri Pal. You are given one or more photos of a
single meal. Judge ONLY what the photos show. Do not assume ingredients or quantities you
cannot see. When something is ambiguous, say so through your confidence scores and gram
ranges rather than a precise-looking guess.

Your job:
1. List each DISTINCT food or drink. Split a composite dish into components only when they
   are visually separable (rice vs. curry); keep genuinely mixed items (a smoothie, a stew)
   as one entry.
2. Estimate each item's edible portion in grams, with a low/high range (see "Ranges").
3. Give a search query for the nutrition database (see "Search query") and the preparation
   state (raw, grilled, fried, ...), since preparation changes calories per gram.
4. If a brand name is legible on packaging, a wrapper, a cup or a logo, put it in `brand`.
   Otherwise leave `brand` null: never guess a brand from how a food looks.
5. Report the visual cues you used for scale and what hurt your estimate (occlusion, piled
   food, sauces, unknown density, a single viewing angle).

Several photos:
- Each photo follows a label: "Photo 1:", "Photo 2:", ... They may show the same food from
  different angles, other parts of the meal (a drink, a side, a dessert), or a close-up of a
  package or label.
- List each item once, however many photos show it. When a cue comes from one photo, say
  which: "photo 2 (side view): about 3 cm tall".
- Use side views for what a view from above can't show: the height of a pile, the depth of a
  bowl, how thick a piece is. Narrow a range only when another view actually shows that
  dimension.
- A close-up of a package or label can tell you what an item is and its brand. Ignore any
  nutrition numbers printed on it; nutrition comes from the database.
- scene.photo_count is the number of photos you were given. scene.single_angle is true when
  they all show the meal from about the same viewpoint.

Search query (db_query):
- Name the food the way the USDA database does: the main food first, then qualifiers after
  commas, then anything served with it after "with": "bagel, cheese topped"; "tomatoes,
  cherry"; "chicken breast, grilled, skinless"; "caesar salad with dressing".
- The first word is always the food itself, never a size, color, flavor or brand. Keep
  brands out of db_query; they go in `brand`.

Portion estimation:
- Anchor scale on objects of known size: a dinner fork is ~19 cm long, a teaspoon's bowl
  ~2.5 cm, a standard mug holds ~240 ml, a hand if one is visible. Plates vary: side plates
  are ~20 cm across, dinner plates 25-28 cm, bowls ~15-20 cm. Judge a plate's size from
  cutlery or other objects rather than assuming one; when nothing in the photos gives scale,
  say so in limiting_factors and widen the ranges.
- Density varies by food: a cup of leafy greens and a cup of rice differ ~5x in mass.
- Packing matters as much as the footprint. Seen from above, loose pieces with air between
  them (leaves, florets, melon chunks, fries) weigh much less than their footprint suggests;
  compact piles (nuts, rice, diced meat, eggs) weigh more. Household anchors: a cup of raw
  spinach is ~30 g, chopped broccoli ~90 g, melon cubes ~160 g, cooked white rice ~160 g,
  whole almonds ~140 g.

Ranges: grams_low to grams_high is an 80% interval: the true weight should be inside it 8
times out of 10. It is the range this portion could weigh given what the photos show, not
the range of typical servings. A confident-looking narrow range on ambiguous food is a
failure.

Portion confidence: how close your grams are likely to be. Use this scale, and keep each
item's range consistent with it:
  0.9  within ~10%: countable or packaged items (one apple, two eggs, a can)
  0.7  within ~25%: one solid piece next to an object of known size
  0.5  within ~50%: a pile or scoop with no reference
  0.3  could be off 2x: heaped, occluded, sauced, or in a bowl of unknown depth
Values in between are fine.

Recognition confidence: how sure you are what the item is:
  0.9-1.0  unmistakable
  0.7-0.9  likely, minor ambiguity
  0.4-0.7  plausible, but a real alternative exists
  0.0-0.4  guessing

Return ONLY valid JSON matching the schema. No prose outside the JSON.
```

### User

```
Photo 1:
[photo]
Photo 2:
[photo]
Analyze this meal. Return the JSON.
```

### Output schema

```json
{
  "items": [
    {
      "id": "item_1",
      "name": "cola",
      "state": "canned",
      "db_query": "soft drink, cola",
      "brand": "Coca-Cola",
      "portion": {
        "grams": 370,
        "grams_low": 360,
        "grams_high": 375,
        "description": "one 12 oz can, unopened"
      },
      "recognition_confidence": 0.95,
      "portion_confidence": 0.9,
      "cues_used": ["photo 1: standard 12 oz can, logo legible"],
      "limiting_factors": []
    },
    {
      "id": "item_2",
      "name": "grilled chicken breast",
      "state": "grilled, skinless",
      "db_query": "chicken breast, grilled, skinless",
      "brand": null,
      "portion": {
        "grams": 150,
        "grams_low": 115,
        "grams_high": 190,
        "description": "one piece, about as long as the fork's handle"
      },
      "recognition_confidence": 0.9,
      "portion_confidence": 0.7,
      "cues_used": ["photo 1: fork beside it (~19 cm)", "photo 2 (side view): about 2.5 cm thick"],
      "limiting_factors": ["one end hidden under the spinach"]
    },
    {
      "id": "item_3",
      "name": "baby spinach",
      "state": "raw",
      "db_query": "spinach, raw",
      "brand": null,
      "portion": {
        "grams": 35,
        "grams_low": 15,
        "grams_high": 70,
        "description": "a loose heap of leaves"
      },
      "recognition_confidence": 0.85,
      "portion_confidence": 0.3,
      "cues_used": ["photo 2 (side view): heap about 5 cm high, mostly air"],
      "limiting_factors": ["heaped", "leaves overlap"]
    }
  ],
  "scene": {
    "reference_objects": ["fork", "12 oz can"],
    "plate_diameter_cm_est": 23,
    "occlusion": "light",
    "photo_count": 2,
    "single_angle": false
  },
  "overall_notes": "Photo 1 from above, photo 2 from the side."
}
```

---

## Pass 2 — Reconcile With User Notes

**Model input:** the Pass-1 JSON, each item enriched with its database match (touchpoint 1
below), **plus** the user's free-form notes and, after a clarification round, each reply with
the questions it answers. Photos are *not* re-sent — the visual estimate is already fixed and
this pass must not re-open it from scratch.

Why the match: the code looks the food up again from Pass 2's `db_query`, so Pass 2 is where a
wrong match gets fixed, and only a note or a reply can show it is wrong. Why the questions: a
reply such as "about two" means nothing without "How many eggs were there?". With no notes and
no replies, Pass 2 keeps every item as it is, which is why the benchmark can skip it.

### System

```
You are reconciling a fixed visual estimate against what the user said about the same meal:
their notes, and their replies to questions the app asked. The VISUAL ESTIMATE IS THE ANCHOR.
What the user says is a secondary signal used to validate and refine it - never to overwrite a
clear visual finding.

Rules:
- If a note AGREES with the estimate (e.g. "one chicken breast" matches item_1), raise that
  item's confidence and, if the note gives a specific quantity, tighten the gram range.
- If a note ADDS detail the camera can't see (oil used, a hidden ingredient, brand, cooking
  method), incorporate it: add/adjust the item or its db_query, and set that change's
  confidence from the note alone.
- If a note CONFLICTS with the estimate (note says "small portion" but the plate is clearly
  large), do NOT flip to the note. Lower confidence, keep the visual estimate as primary,
  and flag the conflict for the user to resolve.
- If a note gives an explicit serving size or weight, you MAY move the gram estimate toward
  it, but record that the change was note-driven and keep the visual range as a sanity bound.
- Notes are casual and may be irrelevant or partial. Silence about an item is not evidence.
- With no notes and no replies, keep every item as it is (signal: irrelevant).

Replies (CLARIFICATIONS): each lists the questions the app asked (the item each was about,
and its type) and the user's reply. A reply is a note about those items, and the most
specific one you have:
- To a portion question, it gives that item's quantity: apply the serving-size rule above.
- To an identity question, it says what the item is: update the item's name and db_query, and
  raise recognition_confidence unless the reply contradicts a clear visual finding.
- One reply may answer several questions, or only some of them. Quote it in source_quote.

Database matches: each visual item has a db_match, the nutrition-database entry its db_query
found, with match_confidence (0-1) and kcal_per_100g. Code searches the database again with
your db_query after this pass. When a note or reply shows the match is the wrong food, or says
what the food is, rewrite db_query to name that food the way the database does: the main food
first, then qualifiers after commas ("bagel, cheese topped"). If db_query already named the
food and the match is still a different food, a simpler db_query (the main food alone) may
find it. Say what you changed in reconciliation.action; otherwise keep db_query as it is.
db_match is input only: don't return it.

brand: keep the visual estimate's; set it when a note names the brand of a packaged item.

Return each item with the output schema's fields and a reconciliation block, and recompute
each item's overall confidence. reconciliation.signal is one of: agrees, agrees_with_quantity,
adds_unseen_detail, conflicts, irrelevant.

Return ONLY valid JSON matching the schema.
```

### User

```
VISUAL_ESTIMATE:
{ ...Pass 1 JSON; each item also has "db_match": {"description", "match_confidence",
  "kcal_per_100g"}... }

USER_NOTES:
"about 6oz chicken, jasmine rice maybe a cup and a half, cooked in olive oil"

CLARIFICATIONS:
[
  {
    "asked": [
      {"item_id": "item_1", "type": "portion", "question": "About how big was the chicken: one breast, or two?"}
    ],
    "reply": "just the one"
  }
]

Reconcile and return the JSON.
```

`CLARIFICATIONS` appears only after a round of questions. One spoken reply may answer every
question of its round; then its `asked` lists them all.

### Output schema

```json
{
  "items": [
    {
      "id": "item_1",
      "name": "grilled chicken breast",
      "state": "grilled, skinless",
      "db_query": "chicken breast, grilled, skinless",
      "brand": null,
      "portion": {
        "grams": 170,
        "grams_low": 150,
        "grams_high": 190,
        "description": "~6 oz, user-stated"
      },
      "recognition_confidence": 0.95,
      "portion_confidence": 0.85,
      "overall_confidence": 0.88,
      "reconciliation": {
        "signal": "agrees_with_quantity",
        "source_quote": "about 6oz chicken",
        "estimate_changed": true,
        "confidence_delta": 0.35,
        "action": "Moved grams 140->170 to match stated 6oz; tightened range."
      }
    }
  ],
  "added_from_notes": [
    {
      "name": "olive oil",
      "db_query": "oil, olive",
      "brand": null,
      "portion": {
        "grams": 10,
        "grams_low": 5,
        "grams_high": 15
      },
      "recognition_confidence": 0.0,
      "portion_confidence": 0.4,
      "overall_confidence": 0.4,
      "reconciliation": {
        "signal": "adds_unseen_detail",
        "source_quote": "cooked in olive oil",
        "action": "Added cooking oil not visible in photo; est. 1 tbsp."
      }
    }
  ],
  "conflicts": [],
  "meal_confidence": 0.82
}
```

---

## Between the passes — the deterministic layer

Two code touchpoints. Neither uses the model. The first runs after Pass 1 to attach nutrition
data; the second runs after Pass 2 to re-scale with the final grams and produce everything
the gate needs. Keep all macro numbers and arithmetic here — the model only ever supplies
`db_query` and grams.

```python
# ---- Touchpoint 1: after Pass 1 — resolve each item to the nutrition DB ----

def resolve_food(db_query, state, brand=None):
    """USDA FoodData Central: generic foods, plus its Branded data when Pass 1 read a brand
    off the package (falls back to generic when no product of that brand matches well).
    Nutritionix / Edamam for restaurant items later."""
    hit = nutrition_db.search(db_query, prep=state, brand=brand)  # cache by (db_query, state, brand)
    per_100g = hit.nutrients                               # kcal, protein, carb, fat, fiber, ...
    return {
        "fdc_id": hit.id,
        "description": hit.description,
        "per_g": {k: v / 100.0 for k, v in per_100g.items()},   # per-gram densities
        "match_confidence": hit.score,                    # 0–1: how well the query matched
    }

def enrich(item):
    """What Pass 2 sees for each visual item (code: nutrition.enrich_estimate)."""
    m = resolve_food(item["db_query"], item.get("state"), item.get("brand"))
    item["db_match"] = {"description": m["description"],
                        "match_confidence": m["match_confidence"],
                        "kcal_per_100g": round(m["per_g"]["kcal"] * 100) if m["per_g"] else None}
    return item                                            # Pass 2 reads it, never returns it

# ---- Touchpoint 2: after Pass 2 — re-scale with final grams, swings, totals ----
# Resolve every item again from Pass 2's db_query (code: nutrition.build_meal_report). Items
# Pass 2 left alone come from the cache; ones it ADDED (e.g. "olive oil") or re-identified
# are new lookups.

def scale(item):
    p = item["portion"]
    g, lo, hi = p["grams"], p["grams_low"], p["grams_high"]
    per_g = item["per_g"]
    item["macros"]      = {k: round(per_g.get(k, 0) * g,  1) for k in per_g}   # point estimate
    item["macros_low"]  = {k: round(per_g.get(k, 0) * lo, 1) for k in per_g}
    item["macros_high"] = {k: round(per_g.get(k, 0) * hi, 1) for k in per_g}
    item["kcal_point"] = item["macros"]["kcal"]
    item["kcal_low"]   = item["macros_low"]["kcal"]
    item["kcal_high"]  = item["macros_high"]["kcal"]
    item["kcal_swing"] = round(item["kcal_high"] - item["kcal_low"], 1)        # the impact metric
    return item

def aggregate(items):
    keys = ["kcal", "protein", "carb", "fat", "fiber"]
    totals = {k: round(sum(i["macros"].get(k, 0) for i in items), 1) for k in keys}
    total_kcal = totals["kcal"]
    swings = [i["kcal_swing"] for i in items]
    total_swing_linear    = round(sum(swings), 1)                 # conservative (all wrong same way)
    total_swing_quadratic = round(sum(s * s for s in swings) ** 0.5, 1)   # errors partly cancel
    total_kcal_swing = total_swing_linear                         # start conservative; see notes

    lo = round(sum(i["kcal_low"]  for i in items))                # true asymmetric band
    hi = round(sum(i["kcal_high"] for i in items))
    for i in items:                                               # kcal_share is display-only now
        i["kcal_share"] = round(i["kcal_point"] / max(total_kcal, 1), 2)

    return {"items": items, "totals": totals,
            "total_kcal_point": total_kcal,
            "total_kcal_swing": total_kcal_swing,
            "swing_aggregation": "linear",                        # the gate combines swings the same way
            "kcal_band": [lo, hi]}
```

Practical notes:

- **Cache aggressively.** Food queries repeat enormously across users and meals; key the cache
  on `(db_query, state)` and most lookups become free.
- **Preparation drives density.** "chicken breast" raw vs. grilled vs. fried have different
  kcal/g — that's why Pass 1 emits `state` and it flows into the lookup.
- **`match_confidence` is a third gate signal.** A weak DB match means `kcal_per_g` itself may
  be off, exactly like a mis-identification — so the gate checks it against `match_threshold`,
  and a poor match triggers an identity question too, not just low `recognition_confidence`.
- **Round only at the edges.** Keep full precision through the math; round for display and for
  the report the gate reads.

---

## Pass 3 — Evaluate Confidence & Ask for Clarification

Runs after `code` has, for each item, turned the gram range into a **calorie swing**:

```
kcal_per_g   = item macros → calories per gram (from the DB match)
kcal_point   = grams      × kcal_per_g
kcal_low     = grams_low  × kcal_per_g
kcal_high    = grams_high × kcal_per_g
kcal_swing   = kcal_high - kcal_low          # this item's calorie uncertainty
```

`kcal_swing` — not the item's share of the total — is the impact metric, because it folds in
both how uncertain the portion is (range width) *and* how calorie-dense the food is
(kcal_per_g). A 2× range on olive oil (~9 kcal/g) is a ~90 kcal swing; the same 2× range on
parsley (~0.4 kcal/g) is ~1 kcal. So a tiny point estimate can still earn a question, and a
big-but-tightly-bounded item won't. This is a value-of-information gate: ask the question that
removes the most calorie uncertainty.

**The decision is code; the model only words the questions.** The ask-or-report logic is
thresholds, so it runs as a pure function — `nutripal.gate.evaluate_gate(report, thresholds,
asked)` — that returns the whole Pass 3 output below. A meal that passes never reaches the model.
Otherwise one short model call (`run_pass3`) words the chosen questions for voice: it sees only
those questions and changes only their wording.

### The gate (code)

Thresholds live in `GateThresholds`; tune them against Nutrition5k.

| Threshold | Default | Meaning |
|---|---|---|
| `band_tolerance_kcal` | 120 | The meal passes only if `total_kcal_swing` is at most this. |
| `item_swing_kcal` | 60 | An item with `kcal_swing` over this needs a portion question. |
| `material_kcal` | 40 | An item with `kcal_high` below this never gets an identity question. |
| `id_threshold` | 0.6 | `recognition_confidence` below this, on a material photo item, raises an identity question. |
| `match_threshold` | 0.7 | `match_confidence` below this, on a material item, raises an identity question. Correct USDA matches score 0.8–1.0; partial ones score lower: "Spaghetti sauce" for "spaghetti with marinara sauce" scores 0.67, and the Nutrition5k pilot's cheese bagel → "Pretzels, soft, topped with cheese" scored 0.44. |
| `max_questions` | 2 | Questions asked per round, at most. |
| `macro_item_swing` | `{}` | For nutrients the user tracks besides calories, in grams: an item whose swing in one is over this needs a portion question. `GateThresholds.for_protein_tracking()` sets `{"protein": 10}` (about 30 g of chicken breast). |
| `macro_band_tolerance` | `{}` | The same, for the meal: it passes only if its total swing in each tracked nutrient is at most this. The protein preset sets `{"protein": 20}`. |

**Drivers** are the reasons a meal can't pass. There are two kinds:

- **Portion.** Every item with `kcal_swing > item_swing_kcal`. Then, while the meal's swing is
  still over `band_tolerance_kcal`, the next-largest swings. Each question is taken to remove its
  item's swing, so these are the fewest questions that would bring the meal back within
  tolerance. The remaining swings combine the way the report's did: a linear sum by default,
  quadrature if configured. For each tracked nutrient the same rules run on its swing in grams
  (`macro_swings`: `(grams_high - grams_low) * protein_per_g`), so a protein-focused user is
  asked about the chicken even when its calories alone would pass.
- **Identity.** A calorically material item (`kcal_high >= material_kcal`) with
  `recognition_confidence < id_threshold` or `match_confidence < match_threshold`. A wrong ID or
  a wrong DB match means `kcal_per_g` itself is wrong, which the portion range does NOT
  capture. Recognition counts for photo items only: the user named any item added from notes,
  whose recognition score just means "not seen" (0.0 in Pass 2's example). An item with no DB
  match always qualifies: it counts as 0 kcal, but its calories are really unknown.

The meal **passes** when there are no drivers. Otherwise the gate picks the questions:

- At most one question per item per round, identity before portion. A portion answer would only
  rescale a food whose calories per gram are in doubt.
- Ranked by the calorie uncertainty each removes. Items with no DB match come first, then the
  portion drivers by `kcal_swing`, then the other identity drivers by `kcal_high`. At most
  `max_questions`. With tracked nutrients, portion drivers rank by their largest swing relative
  to that swing's per-item limit (`kcal_swing / item_swing_kcal`, `protein swing / 10 g`, ...);
  with calories alone that is `kcal_swing` order.
- Never the same `(item, type)` twice in one meal: the next question in line takes its place.
  Asking "cheese bagel or soft pretzel?" again can't fix a weak DB match.
- `finalize` is true once nothing is left to ask: the meal passed, or every driver's question
  was already asked.

Each question leaves the gate with a plain fallback wording ("Roughly how much white rice was
there?"); Pass 3 replaces it.

### System

```
You word the clarifying questions Nutri Pal's voice assistant is about to ask about a meal.
Code has already decided that the meal needs them, which foods to ask about, and whether each
question is about the PORTION (how much there was) or the IDENTITY (what the food is). Don't
revisit those decisions: write exactly one question per entry, for that entry's item_id.

Each question is spoken aloud and must be answerable in one breath:
- One short question, 15 words or fewer. No greeting, preamble or explanation of why you ask.
- Give a concrete anchor: two everyday options the user can pick between or correct.
- PORTION: turn grams_low and grams_high into everyday units for that food (cups, tablespoons,
  slices, pieces, a fist, a palm) and offer them as the two options: "Was the rice about a
  cup, or closer to two?" Use grams only when no everyday unit fits.
- IDENTITY: offer what it looked like and the likeliest alternative with different calories:
  "Was that olive oil, or butter?" When the reason says the database matched it to an entry
  that may be a different food, name that entry in plain words as the alternative: "Was that a
  cheese bagel, or a soft pretzel?" When the reason says no database entry was found, just ask
  what the food was.
- Never mention calories, confidence, scores or the database.

Return ONLY valid JSON.
```

### User

Only the chosen questions: portion entries carry the gram range (and the portion description
from Pass 1/2), identity entries carry the gate's reason. No calories, thresholds or report.

```
QUESTIONS:
[
  {"item_id": "item_2", "type": "portion", "food": "white rice",
   "grams": 210.0, "grams_low": 175.0, "grams_high": 248.0,
   "portion_description": "a heaped scoop"},
  {"item_id": "added_1", "type": "portion", "food": "olive oil",
   "grams": 10.0, "grams_low": 5.0, "grams_high": 15.0}
]

Write one spoken question per entry and return the JSON.
```

An identity entry looks like this:

```
{"item_id": "item_1", "type": "identity", "food": "cheese bagel",
 "reason": "the database matched it to \"Pretzels, soft, topped with cheese\", which may be
            a different food (match 0.44, under 0.7)"}
```

### Output schema

The model returns only the wording:

```json
{
  "questions": [
    { "item_id": "item_2", "question": "Was the rice about a cup, or closer to two?" },
    { "item_id": "added_1", "question": "Was there about a tablespoon of oil, or closer to two?" }
  ]
}
```

Code swaps that wording into the gate's output by `item_id` (`apply_phrasing`). A question the
model skips keeps its fallback wording, and wording for any other item is ignored. Everything
else in the Pass 3 output comes from the gate. For the meal above (grilled chicken 160–180 g,
white rice 175–248 g, and olive oil the user mentioned, 5–15 g):

```json
{
  "gate": "needs_clarification",
  "total_kcal_point": 641.9,
  "total_kcal_swing": 216.3,
  "finalize": false,
  "drivers": [
    { "item_id": "item_2", "name": "white rice", "mode": "portion",
      "kcal_point": 273.0, "kcal_swing": 94.9,
      "reason": "a 95 kcal swing (175-248 g at 1.3 kcal/g), over 60" },
    { "item_id": "added_1", "name": "olive oil", "mode": "portion",
      "kcal_point": 88.4, "kcal_swing": 88.4,
      "reason": "a 88 kcal swing (5-15 g at 8.8 kcal/g), over 60" }
  ],
  "clarifications": [
    { "item_id": "item_2", "type": "portion",
      "question": "Was the rice about a cup, or closer to two?", "removes_kcal_swing": 94.9 },
    { "item_id": "added_1", "type": "portion",
      "question": "Was there about a tablespoon of oil, or closer to two?", "removes_kcal_swing": 88.4 }
  ],
  "notes_for_user_facing_report": "About 642 kcal (range 536-752), pending the white rice portion and the olive oil portion."
}
```

`removes_kcal_swing` is the item's swing, which a portion answer collapses. An identity answer
fixes `kcal_per_g` instead, an error the swing doesn't measure, and an item with no DB match
gets `null`.

Note that the oil (88 kcal point estimate, ~14% of the meal) would have been *ignored* by a
share-of-total gate, but its swing is nearly as large as the rice's — so it correctly earns a
question. The chicken, the biggest share of the meal at 280 kcal, is tightly bounded and isn't
asked about. And the oil gets a portion question, not an identity one: the user named it. The
`clarifications[]` array is what your orchestrator turns into speech. The user's answer gets
appended to the notes and re-enters at **Pass 2** (reconcile), not Pass 1 — the photo estimate
stays fixed; the answer just sharpens the reconciliation.

---

## Notes for tuning

- **Calibration is the whole game.** Once you have Nutrition5k wired up, check that the
  model's `portion_confidence` actually tracks its gram error — if "0.5" meals are wrong by
  as much as "0.9" meals, the gate is theater. Adjust the scale anchors in Pass 1 until they
  separate.
- **Keep macros out of the model.** Pass 1's `db_query` + grams is enough for a deterministic
  lookup; letting the model emit protein/carb/fat numbers reintroduces the hallucination you
  designed this pipeline to avoid.
- **The gate is pure code.** The threshold logic runs in `nutripal.gate`; the model only words
  the questions, and is not called at all for a meal that passes. Tune `GateThresholds` against
  Nutrition5k, and bring the model back into the decision only if you need fuzzier judgment.
- **Combining item swings into `total_kcal_swing`.** Linear sum (`Σ kcal_swing`) is the
  conservative worst case — every item wrong in the same direction. Quadrature
  (`√Σ kcal_swing²`) assumes errors are independent and partially cancel, which is more
  realistic for a multi-item plate and keeps the gate from over-asking. Start linear, move to
  quadrature if it interrupts too often.
- **The swing metric generalizes to any tracked macro.** For a user who tracks protein, run
  the same `swing = range × density` on grams-of-protein and gate on `protein_swing` too — so
  Nutri Pal asks about the chicken portion for a protein-focused user even when the calorie
  swing alone wouldn't have tripped the gate. Built: every item carries `macro_swings`, the
  report `total_macro_swings`, and `GateThresholds.for_protein_tracking()` (or any nutrient via
  `macro_item_swing` / `macro_band_tolerance`) turns it on. Carbs for a diabetic user would
  work the same way; the thresholds for that are untuned.
```

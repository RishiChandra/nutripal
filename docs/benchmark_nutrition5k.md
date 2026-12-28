# Nutrition5k benchmark

How accurate is the photo pipeline, and does its uncertainty mean anything? The design treats
portion size as the dominant error source and says calibration is the whole game: if Pass 1's
`portion_confidence` and gram ranges don't track its real error, the clarification gate is
cosmetic. This benchmark measures both against
[Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) (Thames et al.,
CVPR 2021): cafeteria plates weighed ingredient by ingredient, each with an overhead photo.

## What runs

For each plate: the overhead photo (640x480) goes through **Pass 1** (blind vision), and the
items go straight to the **USDA layer** (`build_meal_report`). Nutrition5k has no user notes,
so Pass 2 is skipped: with nothing to reconcile it could only copy Pass 1. Pass 3 isn't needed
to score accuracy.

Plates come from the official split of the plates that have overhead photos
(`dish_ids/splits/depth_test_ids.txt`, 507 plates), in a fixed shuffled order (`--seed`).

## Metrics

Code: `src/nutripal/benchmark/scoring.py`.

- **Accuracy**, as the dataset's own eval script defines it: MAE, and MAE % = mean absolute
  error / mean true value, for kcal, weight, fat, carb and protein. Compared with a
  mean-guess baseline (always predict the average training plate). `predictions.csv` is in
  the eval script's format, so its official numbers can be reproduced.
- **Range coverage**: how often the true weight falls inside Pass 1's `grams_low`-`grams_high`
  (per item and per plate), and the true kcal inside the report's `kcal_band`.
- **Calibration**: Spearman correlations with permutation p-values.
  - `portion_confidence` and the range width against gram error.
  - `total_kcal_swing` against kcal error. It must beat a fixed ±% band around the estimate,
    which also grows with plate size; the report also gives both as fractions of the plate.
  - The gram error in each band of the Pass 1 prompt's confidence scale (0.4-0.7 promises
    "could be off by ~50%").
- **Error sources**: median predicted/true ratios of weight and of kcal per gram, separating
  portion errors from identification and database errors.

Per-item numbers need each predicted item paired with a weighed ingredient: greedy on shared
food words, one to one. A "chicken stir fry" can't absorb its peppers and sauce, so the report
also says how much of the true weight the pairs cover.

## Running it

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py fetch --limit 20
```

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py run --limit 20 --dry-run
```

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py run --limit 20
```

- `fetch` copies the metadata (~2.5 MB) and one photo per plate (~0.42 MB each) from Google's
  public bucket into `~/data/nutrition5k` (`--data-dir`). Keep the data outside the repo.
- `run` sends Pass 1 to Claude through the Message Batches API, at half the list price: about
  1.5-2 cents a plate on `claude-opus-5-5`. It won't submit more plates than `--budget` (default
  $1) covers. USDA lookups are free and cached.
- A batch usually finishes within an hour, always within 24 hours. `run` waits and then scores
  (`--wait-minutes` stops waiting sooner). Interrupting is safe: the batch is recorded as soon as
  it is submitted, and the same command collects it later without paying again.
- Refusals and failed requests aren't saved, so the next run submits them again. Batches can't
  use the refusal fallback; `--no-batch` calls the API one plate at a time at full price,
  where a refusal falls back to another model.
- Pass 1 results are saved under a fingerprint of everything Pass 1 is sent (model, effort,
  prompts, schema, photo labels) and reused while it stays the same: a bigger `--limit` only
  pays for the new plates. Batched and one-at-a-time results share the same store.
- `--prompt pilot` sends Pass 1 exactly as the pilot did (frozen in
  `src/nutripal/benchmark/pilot_prompt.py`) and reuses the pilot's saved results. Comparing the
  current prompt with the pilot's prompt therefore only pays for plates the pilot didn't run.
- Each run writes `report.md`, `summary.json`, `scores.jsonl` and `predictions.csv` to
  `.cache/benchmarks/nutrition5k/runs/<timestamp>/` (gitignored).

## Multi-photo test: overhead alone vs overhead + side photos

Nutri Pal takes several photos of one meal, and Pass 1 is told to widen its ranges when it has
a single angle. The pilot sent only the overhead photo, the hardest case for portions: from
straight above, the height of the food can't be seen. This test sends the same plates with
the same prompt twice, once with the overhead photo alone and once with two side photos added,
and compares the results plate by plate.

Nutrition5k has no side photos, only side videos, so the harness makes photos from them:

- Four cameras film each plate while moving around it. A and D look down from high up, B and
  C from low. The test uses **A and C**: two heights, from opposite sides of the plate.
- Each video is raw H.264: about 40 frames of 1920x1080, 7-13 MB, **filmed upside down**.
  The harness takes the first frame, turns it right side up, and saves it as a 640-pixel-wide
  JPEG, the overhead photo's width. Each extra photo costs about 300 input tokens.
- The first frame decodes from the first ~0.25 MB of its video, so `fetch` downloads only the
  first 1 MB of each video (4 MB if the frame is still cut off). For 100 plates that is about
  200 MB of video instead of about 2 GB.
- 33 of the 507 test plates have no side videos. To score both arms on the same plates, the
  overhead-only arm runs with `--plates-with-side A,C`: it picks the same plates but doesn't
  send their side photos.
- Taking the stills needs PyAV, the package's optional `benchmark` extra:
  `pip install -e ".[benchmark]"` (or `uv pip install -e ".[benchmark]"`).

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py fetch --limit 100 --side A,C
```

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py run --limit 100 --plates-with-side A,C --budget 2
```

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py run --limit 100 --side A,C --budget 2.5
```

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py compare <overhead run> <side run>
```

`compare` reads two runs' `scores.jsonl`, keeps the plates they share, and reports both runs'
accuracy and uncertainty side by side, plus how many plates each got closer on, with a sign
test. The report is saved under `.cache/benchmarks/nutrition5k/comparisons/`.

One caveat: rig cameras frame every plate the same way, from known heights, which handheld
phone photos won't. Read the result as what a well-taken side photo can add.

To see what the revised prompt changed, run the pilot's prompt on the same plates and compare
it with the overhead-only run:

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py run --limit 100 --plates-with-side A,C --prompt pilot --budget 1.5
```

```bash
.venv/bin/python scripts/benchmark_nutrition5k.py compare <pilot-prompt run> <overhead run>
```

## Pilot results (2026-12-12)

19 test plates (a 20th was excluded for a wrong label, see below). They were drawn in the
seed-0 order of `rgb_test`, before the harness switched to the depth split, so a fresh
`--limit 20` picks different plates. Pass 1 on `claude-opus-5-5`, $0.025 per plate (~3.1k
input / 0.6k output tokens), ~6 s per plate.
Small plates: 214 kcal and 181 g on average. With 19 plates every number here is noisy;
one plate accounts for 48% of the total calorie error.

| | MAE | MAE % | Bias % | Mean-guess MAE % |
|---|---|---|---|---|
| kcal | 96 kcal | 45% | +26% | 78% |
| weight | 57 g | 31% | +14% | 64% |
| fat | 8 g | 81% | +47% | 128% |
| carb | 9 g | 49% | +30% | 60% |
| protein | 5 g | 37% | -14% | 108% |

For context only, since the paper evaluated all ~500 test plates and its models are trained on
this cafeteria and camera rig: its mean-guess baseline is ~60% on calories, its 2D model
26% (calories) / 19% (weight), and its best depth-assisted model 17% / 14%. Human estimators
in its 10-image study averaged 41% (nutritionists) and 53% (amateurs) error. The pilot plates
are smaller than the test set's average (the mean guess scores 78% here, 60% there), so the
percentages don't compare directly.

| Uncertainty check | Pilot |
|---|---|
| True item weight inside Pass 1's range | 61% of 33 paired items (ranges ~64% of the estimate wide) |
| True plate weight inside the summed range | 74% |
| True kcal inside the report's kcal band | 63% |
| `portion_confidence` vs item gram error | ρ = -0.31 (p = 0.08) |
| Range width vs item gram error | ρ = +0.08 (p = 0.64) |
| Calorie swing vs kcal error | ρ = +0.74 (p < 0.01) |
| A fixed ±% band (the estimate alone) vs kcal error | ρ = +0.79 (p < 0.01) |

What it says, provisionally:

- **Portion size is the main error, as the design assumed.** Median predicted/true is 1.27
  for weight but 0.99 for kcal per gram: Pass 1 overestimates portions, while USDA densities
  are right on the typical plate. Loose foods were overestimated most (baby spinach 3.5x,
  cantaloupe chunks 2.2x twice, broccoli florets 2x); compact ones were underestimated
  (almonds 0.68x and 0.77x, diced chicken 0.73x).
- **The worst misses are USDA matches, though.** "caesar salad with dressing" matched *caesar
  dressing* (542 kcal/100 g; 48% of all calorie error) and a cheese bagel matched *soft
  pretzel* (score 0.44, which a gate that reads `match_confidence` would question). The same
  flaw sent "cherry tomatoes" to *cherries* on the excluded plate.
- **`portion_confidence` carries little signal yet.** 38 of 44 items sit at 0.4-0.65, the
  most common value is 0.5 (the one in the prompt's example), and none reach 0.9.
- **The gram ranges carry none.** Their width doesn't track the error. Half of all items get
  a range between -33%/+33% and -27%/+42% of the estimate, whatever the food: close to a
  fixed template, like the example's -21%/+32%. And they miss 39% of the time.
- **So the calorie swing adds nothing over plate size yet.** It tracks kcal error no better
  than a fixed ±% band around the estimate would. That still points the gate at the
  calorie-heavy items, a sound default, but not yet at the uncertain ones.

### Re-scored with the head-noun matcher (2026-12-23)

The matcher now cuts an entry that names the query's "with" part ("Salad dressing" for "caesar
salad with dressing") or the first noun of a plural compound ("Cherries" for "cherry
tomatoes"). Re-scoring the same Pass 1 results changed the match on two of the 19 plates; no
other plate moved:

| | MAE % before | MAE % after |
|---|---|---|
| kcal | 45% | 32% (68 kcal, bias +9%) |
| fat | 81% | 38% |
| carb | 49% | 52% |
| protein | 37% | 40% |

- The caesar plate fell from 1,162 to 558 kcal (true: 286). What's left is mostly portion
  error: the pizza was 150 g against 85 g.
- The other plate got worse by luck. "Potato skins" (199 kcal/100 g) had been offsetting Pass 1
  seeing 200 g of egg whites where there were 472 g; "Potato, roasted" (126 kcal/100 g) is the
  right entry for what Pass 1 saw.
- The weak matches now score below the gate's 0.7: caesar salad at 0.53 (the entry has no
  dressing), and the cheese bagel still at 0.44 (soft pretzel). For the bagel, no rule could
  tell its head noun apart without breaking category entries like "Beverages, coffee". The fix
  there is suggestion 6 below.

## Suggested Pass 1 changes

To A/B against the current prompt on the same plates. None of this should be fitted to
Nutrition5k's fixed camera and plates, which users' photos won't share.

_All six are in the Pass 1 prompt since 2026-12-27, along with guidance for several photos
and a `brand` field (see `docs/photo_subagent_prompts.md`). For suggestion 6 the matcher now
requires the first word of a query in USDA order: "bagel, cheese topped" matches *Bagel*, not
the soft pretzel, and "tomatoes, cherry" matches tomatoes. Not measured yet: the next run
compares them with the pilot's prompt (`--prompt pilot`)._

1. **Stop the schema example from setting the defaults.** Its one item (confidence 0.5, range
   -21%/+32%) is what most outputs resemble. Show two contrasting items instead, e.g. a
   countable item at 0.9 with a ±10% range and a loose heap at 0.4 with a ±60% range.
2. **Define the range as an 80% interval:** "the true weight is inside it 8 times in 10". The
   pilot's ranges would need to be ~1.4x wider (in log terms) to get there.
3. **Give portion confidence its own concrete scale, tied to the range:** 0.9 = within ±10%
   (countable or packaged: one apple, two eggs); 0.7 = within ±25% (one solid piece next to a
   reference); 0.5 = within ±50% (a pile, no reference); 0.3 = could be off 2x (heaped,
   occluded, sauced, or a bowl of unknown depth). Since confidence tracks error a little and
   width not at all, code could then derive the range from the confidence.
4. **Add packing to the density guidance.** Seen from above, loose pieces with air between them
   (leaves, florets, melon chunks, fries) weigh far less than their footprint suggests, and
   compact piles (nuts, rice, diced meat, eggs) weigh more. Household anchors help: a cup of
   raw spinach is ~30 g, chopped broccoli ~90 g, melon cubes ~160 g, whole almonds ~140 g.
5. **Don't assume a 26-28 cm plate.** The prompt names one; Pass 1 judged these plates at
   20-26 cm, and a wrong plate size scales every item on it. Plates run ~20-28 cm and bowls
   ~15-20 cm; prefer cutlery when it's visible. The product fix is a known reference, such as
   the user's plate size saved once in settings.
6. **Start `db_query` with the main food noun, the way USDA names foods.** Put qualifiers after
   it and accompaniments after "with": "bagel, cheese topped", "tomatoes, cherry", "caesar
   salad with dressing". Today Pass 1 mixes that order with English order ("cherry
   tomatoes"), so the matcher can't trust the first word. Once Pass 1 is consistent, the
   matcher can require the first word, which tells a bagel from a soft pretzel topped with
   cheese.

## Dataset notes

- `dish_1566501575` is labeled 54 g of brownies, but its photo shows a chicken salad. It is
  listed in `BAD_LABELS` and never picked. Reports list plates whose predicted weight is off
  by more than 3x, so more of these can be found.

- The dish metadata CSVs have no `num_ingrs` column, although the dataset's README lists one:
  each row is the dish id, five totals, then 7 fields per ingredient.
- The `rgb_*` split files also list plates that were only filmed from the side (about 30% of
  all plates); the `depth_*` splits are exactly the plates with overhead photos.
- 240 of the 5,006 plates have zero weight or zero kcal in the metadata (1 in the test
  split). They are scored like any other plate, as the official eval script does.
- Side videos exist for 4,793 plates. They are raw H.264 streams (`.h264`, no container),
  although the README's frame-extraction example reads an `.mp4`, and the frames are upside
  down.

Data: Nutrition5k, © Google, CC BY 4.0.

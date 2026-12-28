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
  1 cent a plate on `claude-opus-5-5` (1.2 cents with two side photos), as measured on 100
  plates. It won't submit more plates than `--budget` (default $1) covers, priced at an upper
  estimate of 1.75 cents a plate. USDA lookups are free and cached.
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

## 100-plate results (2026-12-27)

100 test plates: the first 100 in the seed-0 order of `depth_test` that have side videos from
cameras A and C. Pass 1 on `claude-opus-5-5` at medium effort, through the Batch API, scored
with the matcher as of `88589aa` (re-scored with four USDA misses fixed at the end of this
section). The average plate has 246 kcal and 194 g; the largest miss
is 8% of all calorie error, so no single plate dominates as in the pilot. All three runs took
under 10 minutes and $2.95 in all:

| Run | Photos | Prompt | Cost |
|---|---|---|---|
| Overhead | overhead | current | $0.94 (98 new plates) |
| Side | overhead + side A, C | current | $1.16 |
| Pilot prompt | overhead | the pilot's (`--prompt pilot`) | $0.85 (98 new plates, 1 failed) |

**Verdict: Pass 1's uncertainty is a usable signal for the gate's ranking, but its ranges are
too narrow to read as intervals.** Confidence and range width both track the real gram error,
and the calorie swing tracks the calorie error beyond what plate size explains. But the true
weight falls inside Pass 1's range only 56% of the time, not the 80% the prompt asks for.

### Accuracy (current prompt, overhead photo)

| | MAE | MAE % | Bias % | Mean-guess MAE % |
|---|---|---|---|---|
| kcal | 95 kcal | 39% | +14% | 65% |
| weight | 62 g | 32% | +18% | 53% |
| fat | 7 g | 58% | +11% | 87% |
| carb | 9 g | 41% | +19% | 65% |
| protein | 7 g | 43% | +3% | 89% |

- **Portion size is still the main error.** Median predicted/true is 1.21 for weight and 1.00
  for kcal per gram (pilot: 1.27 and 0.99). Loose foods are still overestimated, e.g. a few
  spinach leaves weighed at 5 g and estimated at 25 g.
- **The worst calorie misses were USDA matches again.** "pork, cooked" and "pork, pulled,
  cooked" matched *Pork, fresh, separable fat, cooked* (626 kcal/100 g, the first at match
  confidence 0.92); "chicken, drumstick and thigh, meat and skin" matched *Chicken, skin
  (drumsticks and thighs)* (443); "salad, tossed, green, without dressing" matched *green
  goddess dressing* (427). Those three plates carried 21% of all calorie error. A fourth plate's
  "bagel, plain, toasted" matched *bagel chips* (451). The entries are a part of the food, what
  the query left out, or a snack made from the food, which the matcher's rules didn't cover
  then. It now cuts all three kinds: re-scored, kcal MAE falls from 39% to 33%, and 7 of the 10
  largest misses left are mainly portion errors (see "Re-scored with the four USDA misses
  fixed" below).
  Grams, ranges and confidence don't depend on the match, so the uncertainty results below
  stand either way.

### Does the uncertainty mean anything?

| Check | Pilot (19 plates) | Now (100 plates) |
|---|---|---|
| True item weight inside Pass 1's range | 61% (ranges 64% of the estimate wide) | 56% of 158 paired items (86% wide) |
| True plate weight inside the summed range | 74% | 75% |
| True kcal inside the report's kcal band | 63% | 64% |
| `portion_confidence` vs item gram error | ρ = -0.31 (p = 0.08) | ρ = -0.28 (p < 0.01) |
| Range width vs item gram error | ρ = +0.08 (p = 0.64) | ρ = +0.40 (p < 0.01) |
| Plate confidence vs plate weight error | ρ = -0.09 (p = 0.72) | ρ = -0.14 (p = 0.15) |
| Calorie swing vs kcal error | ρ = +0.86 | ρ = +0.69 |
| A fixed ±% band (the estimate alone) vs kcal error | ρ = +0.93 | ρ = +0.66 |
| Swing vs kcal error as fractions of the plate (size removed) | ρ = -0.46 (p = 0.05) | ρ = +0.41 (p < 0.01) |

The pilot column is the pilot re-scored with today's matcher.

| `portion_confidence` | The prompt's promise | Items | Median gram error | True weight in range |
|---|---|---|---|---|
| below 0.4 | guessing | 27 | 79% | 56% |
| 0.4-0.7 | could be off by ~50% | 113 | 45% | 54% |
| 0.7-0.9 | minor ambiguity | 18 | 21% | 67% |
| 0.9 and up | textbook-clear | 0 | | |

- **The confidence scale means what it says.** Median gram error falls from 79% below 0.4, to
  45% at 0.4-0.7 (the prompt promises "off by ~50%"), to 21% at 0.7-0.9. The pilot put 29 of
  33 items at 0.4-0.7; the revised prompt uses the whole scale except the top.
- **Wider ranges go with bigger errors** (ρ = +0.40). The pilot's +0.08 was too few plates:
  the pilot's own prompt also shows +0.40 on these plates.
- **The calorie swing points at uncertain plates, not just big ones.** As fractions of the
  plate, swing and kcal error correlate at ρ = +0.41 (p < 0.01). That holds at +0.41 without
  the three bad-match plates, whose wrong densities inflate both. In the pilot this was
  negative. The gate's swing ranking therefore carries information beyond plate size.
- **The ranges are too narrow.** They hold the true weight 56% of the time. Reaching 80% would
  take ranges about 1.75x wider in log terms, partly because the estimates run ~20% high and
  leave the truth below the low end. Until that's fixed, the gate shouldn't treat a range as
  an 80% interval, only as a ranking signal.
- **Plate-level confidence carries no signal** (ρ = -0.14, p = 0.15).

### Side photos don't help yet

The same prompt with two side stills added (camera A from high up, C from low), against the
overhead photo alone, on the same 100 plates:

| | Overhead | Overhead + side |
|---|---|---|
| kcal MAE % | 38.8% | 36.8% |
| weight MAE % | 31.7% | 33.9% |
| weight bias % | +18.4% | +23.4% |
| Median predicted / true weight | 1.21 | 1.28 |
| Items per plate | 3.1 | 3.3 |
| True weight inside the item's gram range | 56% | 49% |
| True kcal inside the report's kcal band | 64% | 57% |

| Plate by plate | Side closer | Overhead closer | Ties | Sign test p |
|---|---|---|---|---|
| kcal | 43 | 50 | 7 | 0.53 |
| weight | 37 | 54 | 9 | 0.09 |

- With side photos, Pass 1 listed more items on 25 plates (fewer on 2) and its plate weight
  came out heavier on 48 plates, lighter on 21. Some extra items are real: dressings, grains
  and small fruit hidden from above. Some look like the same food counted twice across photos:
  two items with overlapping names on 11 plates, against 7 with the overhead photo alone.
- That pushes the existing overestimate further: weight got worse, and calories came out
  level.
- The stills are a weak stand-in for a user's photos. Each is the first frame of a camera
  moving around the plate: some show the whole plate from the side, others only part of it,
  close up. A person framing the whole plate may get more out of a side photo. The result does
  show that Pass 1's counting across photos needs work before extra photos pay off.

### Revised prompt vs the pilot's

The pilot's prompt, sent today exactly as the pilot sent it (same model, same effort), returned
unusable answers for 19 of 97 plates. Most were a single item, sometimes unnamed or named "x",
in under 170 output tokens; the rest had blank `db_query` fields, which the USDA layer counts as
0 kcal. None of the pilot's own 20 answers did this, and the revised prompt did it on none of 101
plates. One more plate ran out of output tokens. Comparing on the 80 plates where both prompts
answered properly:

| | Pilot's prompt | Revised prompt |
|---|---|---|
| kcal MAE % | 51.2% | 39.2% |
| weight MAE % | 38.5% | 32.5% |
| Median predicted / true weight | 1.30 | 1.22 |
| True weight inside the item's gram range | 47% (ranges 73% wide) | 59% (88% wide) |
| True kcal inside the report's kcal band | 52% | 64% |
| Items below 0.4 / 0.4-0.7 / 0.7-0.9 confidence (all 100 plates) | 4 / 127 / 9 | 27 / 113 / 18 |

| Plate by plate | Revised closer | Pilot's closer | Ties | Sign test p |
|---|---|---|---|---|
| kcal | 41 | 34 | 5 | 0.49 |
| weight | 46 | 18 | 16 | 0.001 |

The six suggested changes below did what they were meant to: a smaller overestimate, wider
ranges that cover more, and a confidence scale used across its range. Weight is clearly better;
calories are better on average but not plate by plate. The ranges still fall short of 80%.

### Re-scored with the four USDA misses fixed (2026-12-27)

The matcher in `99b6dea` cuts the three kinds of entry behind the four misses: skin or fat that
SR Legacy lists apart from the food (*Pork, fresh, separable fat*), an entry for what the query
says the food is without (*Salad dressing* for "salad, without dressing"), and a plural compound
made from the query's food (*bagel chips* for "bagel"). Of the 571 distinct lookups in the three
runs, 9 changed their match: the five miss queries and four rewordings of them. Re-scoring the
saved Pass 1 answers cost nothing. It moved 4 plates in the overhead run, 3 with side photos and
2 with the pilot's prompt, each closer to the truth; every other plate scored the same. Weights,
ranges and confidence don't depend on the match and are unchanged, so only these rows move:

| Before → after | Overhead | Overhead + side | Pilot's prompt (80 plates) |
|---|---|---|---|
| kcal MAE % | 38.8% → 32.7% | 36.8% → 34.0% | 51.2% → 47.2% |
| kcal bias % | +14.3% → +8.2% | +19.8% → +17.1% | +31.1% → +27.1% |
| fat MAE % (bias %) | 57.6% (+11.1%) → 41.9% (-4.6%) | 50.8% (+10.9%) → 44.1% (+4.2%) | 68.8% (+26.3%) → 58.6% (+16.1%) |
| carb MAE % (bias %) | 41.1% (+18.8%) → 41.2% (+18.8%) | 41.9% (+30.6%) → 42.0% (+30.4%) | 45.7% (+28.8%) → 45.7% (+28.8%) |
| protein MAE % (bias %) | 43.1% (+2.7%) → 40.7% (+5.0%) | 37.1% (+9.5%) → 37.3% (+10.4%) | 47.4% (+24.4%) → 47.8% (+26.2%) |
| True kcal inside the report's kcal band | 64% → 67% | 57% → 58% | 52% → 52% |
| Calorie swing vs kcal error | ρ = +0.69 → +0.67 | ρ = +0.71 → +0.71 | ρ = +0.65 → +0.64 |
| A fixed ±% band vs kcal error | ρ = +0.66 → +0.64 | ρ = +0.66 → +0.66 | ρ = +0.63 → +0.61 |
| Swing vs kcal error as fractions of the plate | ρ = +0.41 → +0.43 | ρ = +0.28 → +0.28 | ρ = +0.24 → +0.26 |
| Plates closer / further | 4 / 0 | 3 / 0 | 2 / 0 |

- **Fat moved most**, since three of the four wrong entries were mostly fat: in the overhead
  run fat MAE fell 16 points and its bias went slightly negative. Calories fell 6 points.
- **The bad matches no longer dominate.** In the overhead run the three bad-match plates carried
  21% of all calorie error; now they carry 7%, and no plate carries more than 5.5% (was 8.4%).
  Of the 10 largest misses left, 7 are mainly portion errors.
- **What the misses match now**, against the gate's identity threshold of 0.7 match confidence:
  - the drumstick and thigh: *Chicken, broilers or fryers, drumstick, meat and skin, cooked,
    roasted* (191 kcal/100 g, 0.83), the right food;
  - the bagel: *Bagels, cinnamon-raisin, toasted* (294, 0.44). The plain toasted bagel (287)
    loses to it by 0.01 for its long name, so the calories are near right, and 0.44 is low
    enough for the gate to ask;
  - the salad: *Cobb salad, no dressing* (93, 0.27), still several times as dense as greens;
    FDC's results for the query hold no plain green salad. At 0.27 the gate can ask what it is;
  - plain and pulled pork: *Bratwurst, pork, cooked* (333; 0.80 for "pork, cooked", 0.53
    pulled). Its density sits among the whole cooked cuts' (239-397), but it is still the wrong
    food, and at 0.80 the gate won't ask. The first-word rule lets an entry through that names
    the food second, as category entries need ("Nuts, almonds"), so it can't tell a sausage
    made of pork from pork.
- **Side photos now trail on calories too**, though not significantly plate by plate. The
  overhead photo alone has 32.7% kcal MAE against 34.0% with side photos, 67% kcal band
  coverage against 58%, and is closer on 51 plates against 42 (7 ties, p = 0.41; before, 50
  against 43, p = 0.53). The side run's earlier calorie lead came from the bad matches, which
  cost the overhead run more.
- **The revised prompt's lead over the pilot's widens.** On the 80 plates: 32.7% kcal MAE
  against 47.2% (was 39.2% against 51.2%), 66% kcal band coverage against 52%, closer on 42
  plates against 32 (6 ties, p = 0.30; was 41 against 34, p = 0.49). Weight is as before.

The verdict stands: the calorie swing still tracks the calorie error (ρ = +0.67), also as a
fraction of the plate (+0.43), and the gram ranges still hold the true weight only 56% of the
time.

## Suggested Pass 1 changes

To A/B against the current prompt on the same plates. None of this should be fitted to
Nutrition5k's fixed camera and plates, which users' photos won't share.

_All six are in the Pass 1 prompt since 2026-12-27, along with guidance for several photos
and a `brand` field (see `docs/photo_subagent_prompts.md`). For suggestion 6 the matcher now
requires the first word of a query in USDA order: "bagel, cheese topped" matches *Bagel*, not
the soft pretzel, and "tomatoes, cherry" matches tomatoes. Measured on 100 plates on
2026-12-27 (see "Revised prompt vs the pilot's" above): weight is clearly better and the ranges
cover more, though not yet 80%._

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
- The 100-plate run flagged two such plates, and both labels match their photos, so the misses
  are Pass 1's: `dish_1563998210` (91 g, mostly chicken, which Pass 1 called 25 g of food
  scraps) and `dish_1558461431` (5 g of spinach leaves, estimated at 25 g).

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

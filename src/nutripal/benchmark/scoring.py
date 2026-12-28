"""Score the photo pipeline against Nutrition5k's weighed ground truth.

Headline numbers follow the dataset's own eval script (``scripts/compute_eval_statistics.py``
in the Nutrition5k repo): MAE, and MAE% = mean absolute error / mean true value, for kcal,
mass, fat, carb and protein. A "mean guess" baseline (always predict the average training
plate) puts them in context.

The rest asks whether the pipeline's uncertainty means anything, which decides whether the
clarification gate is worth having:

- range coverage: how often the true weight falls inside Pass 1's ``grams_low``-``grams_high``
  (per item and per plate), and the true kcal inside the report's ``kcal_band``;
- calibration: Spearman correlation of ``portion_confidence`` with gram error (it should be
  clearly negative) and of ``total_kcal_swing`` with kcal error (clearly positive), each with a
  permutation p-value because pilots are small; plus the gram error in each band of the Pass 1
  prompt's confidence scale (0.4-0.7 promises "portion could be off by ~50%");
- error sources: median predicted/true ratios of weight and of kcal per gram, to tell portion
  errors apart from identification and database errors.

Per-item scores need each predicted item paired with a weighed ingredient. Pairing is greedy
on shared food words and one to one, so a "chicken stir fry" cannot absorb its peppers and
sauce; the summary reports how much of the true weight the pairs cover.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from statistics import mean, median
from typing import Any

from nutripal.nutrition import matching
from nutripal.schemas import (
    MealReport,
    Pass1Item,
    Pass1Output,
    Pass2Item,
    Pass2Output,
    Reconciliation,
)

from .nutrition5k import Dish, Ingredient

FIELDS = ("kcal", "mass", "fat", "carb", "protein")  # the order of Nutrition5k's eval CSVs
UNITS = {"kcal": "kcal", "mass": "g", "fat": "g", "carb": "g", "protein": "g"}
# Bands of the Pass 1 prompt's confidence scale, with what each one promises.
CONFIDENCE_BANDS = (
    (0.0, 0.4, "guessing"),
    (0.4, 0.7, "could be off by ~50%"),
    (0.7, 0.9, "minor ambiguity"),
    (0.9, 1.0, "textbook-clear"),
)
PAIR_THRESHOLD = 0.5  # minimum share of food words in common (Dice) to pair item and ingredient
PERMUTATIONS = 2000
SUSPECT_RATIO = 3.0  # predicted/true weight beyond 3x either way: check the label and the photo


# --- the pipeline without notes ---------------------------------------------------------


def pass1_without_notes(pass1: Pass1Output) -> Pass2Output:
    """What Pass 2 should return when the user gave no notes: Pass 1's items, unchanged.

    Nutrition5k has no notes, so the benchmark scores the blind visual estimate directly and
    skips a model call that could only copy it.
    """
    items = [
        Pass2Item(
            id=item.id,
            name=item.name,
            state=item.state,
            db_query=item.db_query,
            brand=item.brand,
            portion=item.portion,
            recognition_confidence=item.recognition_confidence,
            portion_confidence=item.portion_confidence,
            overall_confidence=min(item.recognition_confidence, item.portion_confidence),
            cues_used=item.cues_used,
            limiting_factors=item.limiting_factors,
            reconciliation=Reconciliation(signal="irrelevant", action="No notes; kept as seen."),
        )
        for item in pass1.items
    ]
    meal_confidence = min((item.overall_confidence for item in items), default=0.0)
    return Pass2Output(items=items, meal_confidence=meal_confidence)


# --- pairing predicted items with weighed ingredients -----------------------------------


def food_words(text: str) -> frozenset[str]:
    """Words that name the food, without preparation, qualifier or shape words."""
    words = frozenset(matching.words(text))
    core = words - matching.COOKED - matching.RAW - matching.QUALIFIERS - matching.SHAPES
    return core or words


def similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Dice coefficient: 1.0 for the same words, 0.0 for none in common."""
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


@dataclass(frozen=True)
class ItemPair:
    """A predicted item next to the weighed ingredient it was paired with."""

    item: str
    ingredient: str
    grams: float
    grams_low: float
    grams_high: float
    true_grams: float
    portion_confidence: float

    @property
    def error_pct(self) -> float:
        """Absolute gram error as a percentage of the true weight."""
        return 100 * abs(self.grams - self.true_grams) / self.true_grams

    @property
    def in_range(self) -> bool:
        return self.grams_low <= self.true_grams <= self.grams_high


def pair_items(
    items: Sequence[Pass1Item],
    ingredients: Sequence[Ingredient],
    *,
    threshold: float = PAIR_THRESHOLD,
) -> list[ItemPair]:
    """Pair predicted items with weighed ingredients: best word match first, one to one."""
    candidates = []
    for i, item in enumerate(items):
        item_words = food_words(f"{item.name} {item.db_query}")
        for j, ingredient in enumerate(ingredients):
            if ingredient.grams <= 0:
                continue
            score = similarity(item_words, food_words(ingredient.name))
            if score >= threshold:
                candidates.append((-score, -ingredient.grams, i, j))

    pairs = []
    taken_items: set[int] = set()
    taken_ingredients: set[int] = set()
    for _, _, i, j in sorted(candidates):
        if i in taken_items or j in taken_ingredients:
            continue
        taken_items.add(i)
        taken_ingredients.add(j)
        item, ingredient = items[i], ingredients[j]
        pairs.append(
            ItemPair(
                item=item.name,
                ingredient=ingredient.name,
                grams=item.portion.grams,
                grams_low=item.portion.grams_low,
                grams_high=item.portion.grams_high,
                true_grams=ingredient.grams,
                portion_confidence=item.portion_confidence,
            )
        )
    return pairs


# --- one plate --------------------------------------------------------------------------


@dataclass
class DishScore:
    """Prediction and ground truth for one plate."""

    dish_id: str
    true: dict[str, float]
    predicted: dict[str, float]
    mass_range: tuple[float, float]  # sum of the items' gram ranges
    kcal_band: tuple[float, float]
    kcal_swing: float
    confidence: float  # mean portion_confidence, weighted by predicted grams
    items: list[str]
    ingredients: list[str]
    pairs: list[ItemPair] = field(default_factory=list)
    unresolved: int = 0  # items with no USDA match, so counted as 0 kcal

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DishScore:
        """Rebuild a score saved with ``to_dict``, e.g. a line of a run's scores.jsonl."""
        values = dict(data)
        values["mass_range"] = tuple(values["mass_range"])
        values["kcal_band"] = tuple(values["kcal_band"])
        values["pairs"] = [ItemPair(**pair) for pair in values.get("pairs", [])]
        return cls(**values)


def score_dish(dish: Dish, pass1: Pass1Output, report: MealReport) -> DishScore:
    """Compare one plate's Pass 1 estimate and meal report with its weighed ground truth."""
    items = pass1.items
    grams = [item.portion.grams for item in items]
    total = sum(grams)
    if total > 0:
        confidence = sum(
            g * item.portion_confidence for g, item in zip(grams, items, strict=True)
        ) / total
    else:
        confidence = mean(item.portion_confidence for item in items) if items else 0.0

    return DishScore(
        dish_id=dish.dish_id,
        true={f: getattr(dish, f) for f in FIELDS},
        predicted={
            "kcal": report.total_kcal_point,
            "mass": total,
            "fat": report.totals.get("fat", 0.0),
            "carb": report.totals.get("carb", 0.0),
            "protein": report.totals.get("protein", 0.0),
        },
        mass_range=(
            sum(item.portion.grams_low for item in items),
            sum(item.portion.grams_high for item in items),
        ),
        kcal_band=(report.kcal_band[0], report.kcal_band[1]),
        kcal_swing=report.total_kcal_swing,
        confidence=confidence,
        items=[f"{item.name} ({item.portion.grams:g} g)" for item in items],
        ingredients=[f"{i.name} ({i.grams:g} g)" for i in dish.ingredients],
        pairs=pair_items(items, dish.ingredients),
        unresolved=sum(
            1 for item in report.items if item.db_match is None or item.db_match.fdc_id is None
        ),
    )


# --- statistics ---------------------------------------------------------------------------


def _ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks; tied values share the average of the ranks they span."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for k in range(start, end + 1):
            ranks[order[k]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rank correlation; None for fewer than 3 points or a constant input."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 3:
        return None
    return _pearson(_ranks(x), _ranks(y))


def correlation(
    x: Sequence[float], y: Sequence[float], *, rounds: int = PERMUTATIONS, seed: int = 0
) -> dict[str, Any]:
    """Spearman's rho with a two-sided permutation p-value (shuffle y, count rho as extreme)."""
    rho = spearman(x, y)
    result: dict[str, Any] = {"n": len(x), "rho": rho, "p": None}
    if rho is None:
        return result
    rank_x, shuffled = _ranks(x), _ranks(y)
    rng = random.Random(seed)
    as_extreme = 0
    for _ in range(rounds):
        rng.shuffle(shuffled)
        r = _pearson(rank_x, shuffled)
        if r is not None and abs(r) >= abs(rho) - 1e-12:
            as_extreme += 1
    result["p"] = (as_extreme + 1) / (rounds + 1)
    return result


def _share(flags: Sequence[bool]) -> float | None:
    return 100 * sum(flags) / len(flags) if flags else None


def _median(values: Sequence[float]) -> float | None:
    return median(values) if values else None


# --- the whole run ------------------------------------------------------------------------


def baseline_means(dishes: dict[str, Dish], ids: Sequence[str]) -> dict[str, float]:
    """The average training plate: the "mean guess" baseline's prediction for every dish."""
    picked = [dishes[dish_id] for dish_id in ids if dish_id in dishes]
    return {f: mean(getattr(dish, f) for dish in picked) for f in FIELDS}


def summarize(
    scores: Sequence[DishScore], *, baseline: dict[str, float] | None = None
) -> dict[str, Any]:
    """Accuracy, range coverage, calibration and error sources over every scored plate."""
    if not scores:
        return {"dishes": 0}

    accuracy = {}
    for f in FIELDS:
        truth = [s.true[f] for s in scores]
        errors = [s.predicted[f] - s.true[f] for s in scores]
        mean_truth = mean(truth)
        row: dict[str, Any] = {"mae": mean(abs(e) for e in errors), "bias": mean(errors)}
        row["mae_pct"] = 100 * row["mae"] / mean_truth if mean_truth else None
        row["bias_pct"] = 100 * row["bias"] / mean_truth if mean_truth else None
        if baseline:
            base = mean(abs(baseline[f] - t) for t in truth)
            row["baseline_mae"] = base
            row["baseline_mae_pct"] = 100 * base / mean_truth if mean_truth else None
        accuracy[f] = row

    usable = [
        s for s in scores if s.true["mass"] > 0 and s.true["kcal"] > 0 and s.predicted["mass"] > 0
    ]
    ratios = {
        "mass": _median([s.predicted["mass"] / s.true["mass"] for s in usable]),
        "kcal_per_gram": _median(
            [
                (s.predicted["kcal"] / s.predicted["mass"]) / (s.true["kcal"] / s.true["mass"])
                for s in usable
            ]
        ),
        "kcal": _median([s.predicted["kcal"] / s.true["kcal"] for s in usable]),
    }

    pairs = [p for s in scores for p in s.pairs]
    coverage = {
        "item_grams": _share([p.in_range for p in pairs]),
        "item_range_width_pct": _median(
            [100 * (p.grams_high - p.grams_low) / p.grams for p in pairs if p.grams > 0]
        ),
        "dish_grams": _share(
            [s.mass_range[0] <= s.true["mass"] <= s.mass_range[1] for s in scores]
        ),
        "dish_kcal": _share(
            [s.kcal_band[0] <= s.true["kcal"] <= s.kcal_band[1] for s in scores]
        ),
    }

    bands = []
    for low, high, promise in CONFIDENCE_BANDS:
        members = [
            p for p in pairs
            if low <= p.portion_confidence < high or (high == 1.0 and p.portion_confidence == 1.0)
        ]
        bands.append(
            {
                "band": f"{low:.1f}-{high:.1f}",
                "promise": promise,
                "items": len(members),
                "median_error_pct": _median([p.error_pct for p in members]),
                "in_range_pct": _share([p.in_range for p in members]),
            }
        )

    sized = [p for p in pairs if p.grams > 0]
    calibration = {
        "item_confidence_vs_error": correlation(
            [p.portion_confidence for p in pairs], [p.error_pct for p in pairs]
        ),
        "item_width_vs_error": correlation(
            [(p.grams_high - p.grams_low) / p.grams for p in sized], [p.error_pct for p in sized]
        ),
        "dish_confidence_vs_mass_error": correlation(
            [s.confidence for s in usable],
            [abs(s.predicted["mass"] - s.true["mass"]) / s.true["mass"] for s in usable],
        ),
        "kcal_swing_vs_kcal_error": correlation(
            [s.kcal_swing for s in scores],
            [abs(s.predicted["kcal"] - s.true["kcal"]) for s in scores],
        ),
        # What a fixed +/-% band around the estimate would score; the swing has to beat it.
        "kcal_estimate_vs_kcal_error": correlation(
            [s.predicted["kcal"] for s in scores],
            [abs(s.predicted["kcal"] - s.true["kcal"]) for s in scores],
        ),
        # Big plates have big swings and big errors; as fractions, plate size drops out.
        "relative_swing_vs_relative_error": correlation(
            [s.kcal_swing / s.predicted["kcal"] for s in usable if s.predicted["kcal"] > 0],
            [
                abs(s.predicted["kcal"] - s.true["kcal"]) / s.true["kcal"]
                for s in usable
                if s.predicted["kcal"] > 0
            ],
        ),
        "confidence_bands": bands,
    }

    true_mass = sum(s.true["mass"] for s in scores)
    pairing = {
        "items": sum(len(s.items) for s in scores),
        "paired": len(pairs),
        "true_grams_paired_pct": (
            100 * sum(p.true_grams for p in pairs) / true_mass if true_mass else None
        ),
    }
    return {
        "dishes": len(scores),
        "accuracy": accuracy,
        "ratios": ratios,
        "coverage": coverage,
        "calibration": calibration,
        "pairing": pairing,
        "unresolved_items": sum(s.unresolved for s in scores),
        "suspect_labels": [
            s.dish_id
            for s in usable
            if not 1 / SUSPECT_RATIO <= s.predicted["mass"] / s.true["mass"] <= SUSPECT_RATIO
        ],
    }


def sign_test(wins: int, losses: int) -> float | None:
    """Two-sided sign test: the chance of a split at least this lopsided if neither side were
    better (ties left out)."""
    n = wins + losses
    if not n:
        return None
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare_runs(a: Sequence[DishScore], b: Sequence[DishScore]) -> dict[str, Any]:
    """Two runs on the plates they share: each run's summary, and plate by plate which run's
    estimate landed closer (e.g. the overhead photo alone vs the same plates with side photos)."""
    by_id = {s.dish_id: s for s in b}
    pairs = [(s, by_id[s.dish_id]) for s in a if s.dish_id in by_id]
    paired = {}
    for f in ("kcal", "mass"):
        changes = [
            abs(y.predicted[f] - y.true[f]) - abs(x.predicted[f] - x.true[f]) for x, y in pairs
        ]
        b_closer, a_closer = sum(c < 0 for c in changes), sum(c > 0 for c in changes)
        paired[f] = {
            "b_closer": b_closer,
            "a_closer": a_closer,
            "ties": len(changes) - b_closer - a_closer,
            "median_change": _median(changes),
            "sign_test_p": sign_test(b_closer, a_closer),
        }
    return {
        "shared": len(pairs),
        "only_a": len(a) - len(pairs),
        "only_b": len(b) - len(pairs),
        "a": summarize([x for x, _ in pairs]),
        "b": summarize([y for _, y in pairs]),
        "paired": paired,
    }


def predictions_csv(scores: Sequence[DishScore]) -> str:
    """Predictions as Nutrition5k's eval script reads them: dish_id, kcal, mass, fat, carb,
    protein - so its official numbers can be reproduced from this file."""
    rows = [",".join([s.dish_id, *(f"{s.predicted[f]:.2f}" for f in FIELDS)]) for s in scores]
    return "".join(row + "\n" for row in rows)


# --- report ---------------------------------------------------------------------------------


def _num(value: float | None, spec: str = ".0f", suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:{spec}}{suffix}"


def _corr(result: dict[str, Any]) -> str:
    if result["rho"] is None:
        return f"n/a (n = {result['n']})"
    return f"ρ = {result['rho']:+.2f}, p = {result['p']:.2f}, n = {result['n']}"


def _clip(entries: Sequence[str], limit: int = 4) -> str:
    shown = ", ".join(entries[:limit])
    return shown + (f", +{len(entries) - limit} more" if len(entries) > limit else "")


def format_report(
    summary: dict[str, Any], meta: dict[str, Any], scores: Sequence[DishScore], *, worst: int = 5
) -> str:
    """A Markdown report of one run."""
    lines = [
        f"# Nutrition5k benchmark: {summary['dishes']} plates "
        f"({meta.get('split', '?')} split, seed {meta.get('seed', '?')})",
        "",
        f"Pass 1 on `{meta.get('model', '?')}`. The dataset has no user notes, so Pass 2 is "
        "skipped (it could only copy Pass 1) and the USDA layer scores Pass 1 directly.",
    ]
    if meta.get("photos"):
        lines.append(f"Photos per plate: {meta['photos']}.")
    if "cost_usd" in meta:
        lines.append(
            f"Model cost of these results: ${meta['cost_usd']:.2f} "
            f"(new calls this run: ${meta.get('spent_usd', 0.0):.2f}). "
            f"Failed plates: {len(meta.get('failures', []))}."
        )
    if not summary["dishes"]:
        return "\n".join(lines) + "\n"

    accuracy = summary["accuracy"]
    lines += [
        "",
        "## Accuracy (Nutrition5k's metrics)",
        "",
        "| | MAE | MAE % | Bias % | Mean-guess MAE % |",
        "|---|---|---|---|---|",
    ]
    for f in FIELDS:
        row = accuracy[f]
        lines.append(
            f"| {f} ({UNITS[f]}) | {_num(row['mae'])} | {_num(row['mae_pct'], '.1f', '%')} "
            f"| {_num(row['bias_pct'], '+.1f', '%')} "
            f"| {_num(row.get('baseline_mae_pct'), '.1f', '%')} |"
        )

    coverage, calibration = summary["coverage"], summary["calibration"]
    lines += [
        "",
        "## Does the uncertainty mean anything?",
        "",
        "| Check | Result | Healthy if |",
        "|---|---|---|",
        f"| True item weight inside Pass 1's range | {_num(coverage['item_grams'], '.0f', '%')} "
        f"of {summary['pairing']['paired']} paired items (median range width "
        f"{_num(coverage['item_range_width_pct'], '.0f', '%')} of the estimate) | most |",
        f"| True plate weight inside the summed range | {_num(coverage['dish_grams'], '.0f', '%')} "
        "| most |",
        f"| True kcal inside the report's kcal band | {_num(coverage['dish_kcal'], '.0f', '%')} "
        "| most |",
        f"| portion_confidence vs item gram error | "
        f"{_corr(calibration['item_confidence_vs_error'])} | clearly negative |",
        f"| Range width (share of the estimate) vs item gram error | "
        f"{_corr(calibration['item_width_vs_error'])} | clearly positive |",
        f"| Plate confidence vs plate weight error | "
        f"{_corr(calibration['dish_confidence_vs_mass_error'])} | clearly negative |",
        f"| Calorie swing vs kcal error | {_corr(calibration['kcal_swing_vs_kcal_error'])} "
        "| clearly positive |",
        f"| A fixed ±% band (the estimate alone) vs kcal error | "
        f"{_corr(calibration['kcal_estimate_vs_kcal_error'])} | below the swing |",
        f"| Same, as fractions of the plate (size removed) | "
        f"{_corr(calibration['relative_swing_vs_relative_error'])} | positive |",
        "",
        "| portion_confidence | Prompt promises | Items | Median gram error | In range |",
        "|---|---|---|---|---|",
    ]
    for band in calibration["confidence_bands"]:
        lines.append(
            f"| {band['band']} | {band['promise']} | {band['items']} "
            f"| {_num(band['median_error_pct'], '.0f', '%')} "
            f"| {_num(band['in_range_pct'], '.0f', '%')} |"
        )

    ratios, pairing = summary["ratios"], summary["pairing"]
    lines += [
        "",
        "## Where the kcal error comes from",
        "",
        f"Median predicted / true: weight {_num(ratios['mass'], '.2f')}, "
        f"kcal per gram {_num(ratios['kcal_per_gram'], '.2f')}, "
        f"kcal {_num(ratios['kcal'], '.2f')}.",
        f"Pairing: {pairing['paired']} of {pairing['items']} predicted items paired with a weighed "
        f"ingredient, covering {_num(pairing['true_grams_paired_pct'], '.0f', '%')} of the true "
        f"weight. Items with no USDA match (counted as 0 kcal): {summary['unresolved_items']}.",
        "",
        f"## Largest kcal misses (top {min(worst, len(scores))})",
        "",
        "| Plate | True | Predicted | Predicted items | Weighed ingredients |",
        "|---|---|---|---|---|",
    ]
    ranked = sorted(scores, key=lambda s: abs(s.predicted["kcal"] - s.true["kcal"]), reverse=True)
    for s in ranked[:worst]:
        lines.append(
            f"| {s.dish_id} | {s.true['kcal']:.0f} kcal, {s.true['mass']:.0f} g "
            f"| {s.predicted['kcal']:.0f} kcal, {s.predicted['mass']:.0f} g "
            f"| {_clip(s.items)} | {_clip(s.ingredients)} |"
        )

    if summary["suspect_labels"]:
        lines += [
            "",
            f"Check these labels against their photos (predicted weight off by more than "
            f"{SUSPECT_RATIO:g}x): {', '.join(summary['suspect_labels'])}.",
        ]
    excluded = meta.get("excluded", [])
    if excluded:
        lines += ["", "## Excluded plates (label contradicts the photo)", ""]
        lines += [f"- {e['dish_id']}: {e['reason']}" for e in excluded]
    failures = meta.get("failures", [])
    if failures:
        lines += ["", "## Failed plates", ""]
        lines += [f"- {f['dish_id']} ({f['stage']}): {f['error']}" for f in failures]
    lines += ["", "Data: Nutrition5k (Thames et al., CVPR 2021), CC BY 4.0."]
    return "\n".join(lines) + "\n"


def format_comparison(result: dict[str, Any], label_a: str, label_b: str) -> str:
    """A Markdown report of ``compare_runs``: the two runs side by side on their shared plates."""
    lines = [f"# Comparison on {result['shared']} shared plates", ""]
    for name, label, extra in (
        ("A", label_a, result["only_a"]),
        ("B", label_b, result["only_b"]),
    ):
        note = f" ({extra} more plates not compared)" if extra else ""
        lines.append(f"- {name}: {label}{note}")
    if not result["shared"]:
        return "\n".join(lines) + "\n"

    def accuracy(f: str, key: str, spec: str) -> Callable[[dict[str, Any]], str]:
        return lambda s: _num(s["accuracy"][f][key], spec, "%")

    def coverage(key: str) -> Callable[[dict[str, Any]], str]:
        return lambda s: _num(s["coverage"][key], ".0f", "%")

    def calibration(key: str) -> Callable[[dict[str, Any]], str]:
        return lambda s: _corr(s["calibration"][key])

    rows = [
        *((f"{f} MAE %", accuracy(f, "mae_pct", ".1f")) for f in FIELDS),
        *((f"{f} bias %", accuracy(f, "bias_pct", "+.1f")) for f in ("kcal", "mass")),
        ("Median predicted / true weight", lambda s: _num(s["ratios"]["mass"], ".2f")),
        ("Items per plate", lambda s: _num(s["pairing"]["items"] / s["dishes"], ".1f")),
        ("Items paired with a weighed ingredient", lambda s: str(s["pairing"]["paired"])),
        ("True weight inside the item's gram range", coverage("item_grams")),
        ("Median range width (share of the estimate)", coverage("item_range_width_pct")),
        ("True kcal inside the report's kcal band", coverage("dish_kcal")),
        ("`portion_confidence` vs item gram error", calibration("item_confidence_vs_error")),
        ("Range width vs item gram error", calibration("item_width_vs_error")),
        ("Calorie swing vs kcal error", calibration("kcal_swing_vs_kcal_error")),
    ]
    lines += ["", "| | A | B |", "|---|---|---|"]
    lines += [f"| {name} | {cell(result['a'])} | {cell(result['b'])} |" for name, cell in rows]
    lines += [
        "",
        "## Plate by plate",
        "",
        "| | B closer | A closer | Ties | Median change in error, B - A | Sign test p |",
        "|---|---|---|---|---|---|",
    ]
    for f in ("kcal", "mass"):
        p = result["paired"][f]
        change = _num(p["median_change"], "+.0f", f" {UNITS[f]}")
        p_value = _num(p["sign_test_p"], ".3f")
        lines.append(
            f"| {f} | {p['b_closer']} | {p['a_closer']} | {p['ties']} | {change} | {p_value} |"
        )
    return "\n".join(lines) + "\n"

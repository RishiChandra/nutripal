"""Nutrition5k, just enough of it to score the photo pipeline (Thames et al., CVPR 2021).

Google's public bucket holds ~5,000 cafeteria plates, each weighed ingredient by ingredient
as it was assembled. We use three parts of it:

- ``metadata/dish_metadata_cafe{1,2}.csv``: ground truth per dish (kcal, grams, fat, carb,
  protein) and per ingredient;
- ``dish_ids/splits/depth_{train,test}_ids.txt``: the official split of the plates that have
  overhead imagery (the ``rgb`` splits also cover the ~30% filmed only from the side);
- ``imagery/realsense_overhead/<dish_id>/rgb.png``: one 640x480 overhead photo per dish.

Paths here are relative to the dataset root, in the bucket and in the local copy alike, so a
local data folder mirrors the bucket. The data is CC BY 4.0; keep it outside the repo.
"""
from __future__ import annotations

import csv
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import httpx

BUCKET_URL = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
DISH_METADATA = ("metadata/dish_metadata_cafe1.csv", "metadata/dish_metadata_cafe2.csv")
SPLITS = {
    "train": "dish_ids/splits/depth_train_ids.txt",
    "test": "dish_ids/splits/depth_test_ids.txt",
}
# Each row: dish_id, total_calories, total_mass, total_fat, total_carb, total_protein, then
# per ingredient: id, name, grams, calories, fat, carb, protein. (The dataset's README also
# lists a num_ingrs column after the totals; the files have none.)
DISH_FIELDS = 6
INGREDIENT_FIELDS = 7

# Plates whose metadata contradicts their photo, found by looking. They are never picked.
BAD_LABELS = {
    "dish_1566501575": "photo shows a chicken salad in a bowl; the metadata says 54 g of brownies",
}


def overhead_rgb(dish_id: str) -> str:
    """Path of a dish's overhead photo, relative to the dataset root."""
    return f"imagery/realsense_overhead/{dish_id}/rgb.png"


@dataclass(frozen=True)
class Ingredient:
    id: str
    name: str
    grams: float
    kcal: float
    fat: float
    carb: float
    protein: float


@dataclass(frozen=True)
class Dish:
    """One plate's weighed ground truth: totals plus every ingredient."""

    dish_id: str
    kcal: float
    mass: float
    fat: float
    carb: float
    protein: float
    ingredients: tuple[Ingredient, ...]


def _parse_row(row: list[str]) -> Dish:
    if len(row) < DISH_FIELDS:
        raise ValueError(f"expected at least {DISH_FIELDS} fields, got {len(row)}")
    dish_id = row[0].strip()
    kcal, mass, fat, carb, protein = (float(value) for value in row[1:DISH_FIELDS])
    rest = row[DISH_FIELDS:]
    if len(rest) % INGREDIENT_FIELDS:
        raise ValueError(
            f"{len(rest)} ingredient fields is not a multiple of {INGREDIENT_FIELDS}"
        )
    ingredients = tuple(
        Ingredient(
            id=rest[i].strip(),
            name=rest[i + 1].strip(),
            grams=float(rest[i + 2]),
            kcal=float(rest[i + 3]),
            fat=float(rest[i + 4]),
            carb=float(rest[i + 5]),
            protein=float(rest[i + 6]),
        )
        for i in range(0, len(rest), INGREDIENT_FIELDS)
    )
    return Dish(dish_id, kcal, mass, fat, carb, protein, ingredients)


def parse_dish_metadata(lines: Iterable[str]) -> tuple[dict[str, Dish], list[str]]:
    """Parse dish metadata rows into dishes, plus a note for every row that couldn't be read."""
    dishes: dict[str, Dish] = {}
    problems: list[str] = []
    for line_no, row in enumerate(csv.reader(lines), start=1):
        if not row or not row[0].strip():
            continue
        try:
            dish = _parse_row(row)
        except ValueError as exc:
            problems.append(f"line {line_no} ({row[0].strip()}): {exc}")
            continue
        dishes[dish.dish_id] = dish
    return dishes, problems


def load_dishes(data_dir: Path) -> tuple[dict[str, Dish], list[str]]:
    """Ground truth for every dish in the local copy of both metadata files."""
    dishes: dict[str, Dish] = {}
    problems: list[str] = []
    for name in DISH_METADATA:
        with open(data_dir / name, newline="", encoding="utf-8") as handle:
            found, issues = parse_dish_metadata(handle)
        dishes.update(found)
        problems += [f"{name} {issue}" for issue in issues]
    return dishes, problems


def read_ids(path: Path) -> list[str]:
    """Dish ids from a split file, one per line."""
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def shuffled(ids: Iterable[str], seed: int = 0) -> list[str]:
    """A fixed random order of ``ids``: taking more dishes extends a smaller pick."""
    order = sorted(set(ids))
    random.Random(seed).shuffle(order)
    return order


def download(path: str, data_dir: Path, client: httpx.Client) -> str:
    """Copy one dataset file from the public bucket into ``data_dir``, mirroring its layout.

    Returns ``"present"`` (already there; nothing fetched), ``"downloaded"``, or ``"missing"``
    (the bucket has no such file - not every dish has every photo).
    """
    target = data_dir / path
    if target.exists():
        return "present"
    response = client.get(f"{BUCKET_URL}/{path}")
    if response.status_code == 404:
        return "missing"
    response.raise_for_status()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(response.content)
    partial.replace(target)  # never leave a half-written file under the real name
    return "downloaded"

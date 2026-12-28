"""Nutrition5k, just enough of it to score the photo pipeline (Thames et al., CVPR 2021).

Google's public bucket holds ~5,000 cafeteria plates, each weighed ingredient by ingredient
as it was assembled. We use four parts of it:

- ``metadata/dish_metadata_cafe{1,2}.csv``: ground truth per dish (kcal, grams, fat, carb,
  protein) and per ingredient;
- ``dish_ids/splits/depth_{train,test}_ids.txt``: the official split of the plates that have
  overhead imagery (the ``rgb`` splits also cover the ~30% filmed only from the side);
- ``imagery/realsense_overhead/<dish_id>/rgb.png``: one 640x480 overhead photo per dish;
- ``imagery/side_angles/<dish_id>/camera_{A,B,C,D}.h264``: side views, filmed by four cameras
  looking down at the plate (A and D from high up, B and C from low) while they move around
  it. The dataset has no side photos, so the multi-photo test takes a still from the start of
  each video (``extract_still``). 33 of the 507 ``depth_test`` plates have no side videos.

Paths here are relative to the dataset root, in the bucket and in the local copy alike, so a
local data folder mirrors the bucket. The only local-only files, the heads of side videos and
the stills taken from them, have names the bucket doesn't use. The data is CC BY 4.0; keep it
outside the repo.
"""
from __future__ import annotations

import csv
import random
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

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


SIDE_CAMERAS = ("A", "B", "C", "D")
# Each side video is raw H.264: ~40 frames of 1920x1080, 7-13 MB, filmed upside down. Its first
# frame decodes from the first ~0.25 MB, so only the head of each video is fetched.
SIDE_HEAD_BYTES = 1_000_000
SIDE_STILL_WIDTH = 640  # the overhead photo's width: every photo costs about the same tokens
JPEG_QUALITY = 2  # FFmpeg's scale: 2 is near lossless, 31 is worst


def overhead_rgb(dish_id: str) -> str:
    """Path of a dish's overhead photo, relative to the dataset root."""
    return f"imagery/realsense_overhead/{dish_id}/rgb.png"


def side_video(dish_id: str, camera: str) -> str:
    """Path of one of a dish's side-angle videos, relative to the dataset root."""
    return f"imagery/side_angles/{dish_id}/camera_{camera}.h264"


def side_head(dish_id: str, camera: str) -> str:
    """Local only: the first bytes of a side video, enough for its first frame."""
    return f"imagery/side_angles/{dish_id}/camera_{camera}.head.h264"


def side_still(dish_id: str, camera: str) -> str:
    """Local only: the photo taken from the first frame of a side video."""
    return f"imagery/side_angles/{dish_id}/camera_{camera}.frame0.jpg"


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


def download(
    path: str,
    data_dir: Path,
    client: httpx.Client,
    *,
    first_bytes: int | None = None,
    save_as: str | None = None,
) -> str:
    """Copy one dataset file from the public bucket into ``data_dir``, mirroring its layout.

    With ``first_bytes``, fetch only the start of the file (an HTTP range request) and save it
    under ``save_as``, so a partial file never sits under a name the bucket uses.

    Returns ``"present"`` (already there; nothing fetched), ``"downloaded"``, or ``"missing"``
    (the bucket has no such file - not every dish has every photo).
    """
    if first_bytes is not None and save_as is None:
        raise ValueError("a partial download needs a name of its own (save_as)")
    target = data_dir / (save_as or path)
    if target.exists():
        return "present"
    headers = {"Range": f"bytes=0-{first_bytes - 1}"} if first_bytes else None
    response = client.get(f"{BUCKET_URL}/{path}", headers=headers)
    if response.status_code == 404:
        return "missing"
    response.raise_for_status()
    content = response.content[:first_bytes] if first_bytes else response.content
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(content)
    partial.replace(target)  # never leave a half-written file under the real name
    return "downloaded"


def parse_cameras(value: str) -> tuple[str, ...]:
    """Side cameras from a list such as "A,C" or "ac": in order, without repeats."""
    picked = tuple(dict.fromkeys(c for c in value.upper() if c.isalnum()))
    if not picked or any(c not in SIDE_CAMERAS for c in picked):
        raise ValueError(f"side cameras are {', '.join(SIDE_CAMERAS)}; got {value!r}")
    return picked


def pick_plates(
    data_dir: Path,
    split: str,
    seed: int,
    limit: int,
    dishes: dict[str, Dish],
    needs: tuple[str, ...] = (),
) -> tuple[list[str], list[str]]:
    """The first ``limit`` plates of the split's fixed order that have ground truth, an
    overhead photo and a still from each side camera in ``needs``, plus the known mislabeled
    plates passed over on the way."""
    picked, excluded = [], []
    for dish_id in shuffled(read_ids(data_dir / SPLITS[split]), seed):
        if len(picked) == limit:
            break
        photos = [overhead_rgb(dish_id), *(side_still(dish_id, camera) for camera in needs)]
        if dish_id in BAD_LABELS:
            excluded.append(dish_id)
        elif dish_id in dishes and all((data_dir / photo).exists() for photo in photos):
            picked.append(dish_id)
    return picked, excluded


def ensure_side_still(dish_id: str, camera: str, data_dir: Path, client: httpx.Client) -> str:
    """Make sure one side still exists, fetching the head of its video if needed.

    Returns ``"present"`` (nothing fetched), ``"downloaded"``, ``"missing"`` (the plate has no
    such video) or ``"incomplete"`` (its first frame was still cut off in 4x the usual head).
    """
    still = data_dir / side_still(dish_id, camera)
    if still.exists():
        return "present"
    whole = data_dir / side_video(dish_id, camera)
    if whole.exists():  # a complete video, fetched by hand
        return "present" if extract_still(whole, still) else "incomplete"
    head = data_dir / side_head(dish_id, camera)
    for size in (SIDE_HEAD_BYTES, 4 * SIDE_HEAD_BYTES):
        head.unlink(missing_ok=True)
        outcome = download(
            side_video(dish_id, camera),
            data_dir,
            client,
            first_bytes=size,
            save_as=side_head(dish_id, camera),
        )
        if outcome == "missing":
            return "missing"
        # A head shorter than asked for is the whole video, so its first frame is complete.
        if extract_still(head, still) >= 2 or head.stat().st_size < size:
            return "downloaded"
        still.unlink(missing_ok=True)
    return "incomplete"


def extract_still(
    video: Path, out: Path, *, width: int = SIDE_STILL_WIDTH, video_format: str = "h264"
) -> int:
    """Save a side video's first frame as a JPEG photo, turned right side up and ``width``
    pixels wide.

    Returns how many frames the file holds, counting no further than 2 (0 means no still was
    saved). A video head can end partway through a frame, so frame 0 is known to be whole only
    once a second frame begins, or when the file is the whole video.

    Needs PyAV, the package's optional ``benchmark`` extra; nothing else here does.
    """
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError('side photos need PyAV: pip install -e ".[benchmark]"') from exc

    with av.open(str(video), format=video_format) as container:
        frames: list[Any] = []
        try:
            for packet in container.demux(video=0):
                frames += packet.decode()
                if len(frames) >= 2:
                    break
        except av.error.InvalidDataError:  # the cut at the end of a video head
            pass
        if not frames:
            return 0
        upright = _turn_over(av, frames[0])
        height = round(upright.height * width / upright.width / 2) * 2
        _save_jpeg(av, upright.reformat(width=width, height=height, format="yuvj420p"), out)
        return min(len(frames), 2)


def _turn_over(av: Any, frame: Any) -> Any:
    """Rotate a frame 180 degrees: the side cameras film upside down."""
    graph = av.filter.Graph()
    source = graph.add_buffer(
        width=frame.width, height=frame.height, format=frame.format.name, time_base=Fraction(1, 1)
    )
    hflip, vflip, sink = graph.add("hflip"), graph.add("vflip"), graph.add("buffersink")
    source.link_to(hflip)
    hflip.link_to(vflip)
    vflip.link_to(sink)
    graph.configure()
    frame.pts, frame.time_base = 0, Fraction(1, 1)
    graph.push(frame)
    return graph.pull()


def _save_jpeg(av: Any, frame: Any, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".part")
    frame.pts, frame.time_base = 0, Fraction(1, 1)
    with av.open(str(partial), mode="w", format="mjpeg") as container:
        stream = container.add_stream("mjpeg", rate=1)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = frame.width, frame.height, "yuvj420p"
        # FFmpeg's `-q:v`: a fixed quality, given in its internal lambda units (x118).
        context.options = {"flags": "+qscale", "global_quality": str(JPEG_QUALITY * 118)}
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    partial.replace(out)

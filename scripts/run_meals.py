"""Run the photo -> macro pipeline live on a folder of meal photos (TRACKING.md step 2).

One meal per photo, or per subfolder:

    meals/
        lunch.jpg      a photo on its own is one meal
        lunch.txt      optional notes for it, e.g. "about 6 oz chicken, cooked in butter"
        dinner/        a subfolder is one meal with several photos
            top.heic
            side.jpg
            notes.txt  optional notes for that meal

HEIC photos, and photos bigger than the model can see, are converted with macOS ``sips`` into
a temporary folder; the originals are never touched. Each meal's full result, every model
call's token usage and an estimated cost go to ``.cache/runs/<timestamp>/`` (gitignored).

    .venv/bin/python scripts/run_meals.py ~/meals --dry-run   # check the folder; no API calls
    .venv/bin/python scripts/run_meals.py ~/meals             # run every meal
    .venv/bin/python scripts/run_meals.py ~/meals --only lunch --interactive

Reads ANTHROPIC_API_KEY and USDA_FDC_API_KEY from the repo's .env.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nutripal import analyze_meal
from nutripal.config import Settings, get_settings
from nutripal.model import make_client, pricing
from nutripal.model.pricing import Tokens
from nutripal.nutrition import default_db_and_cache
from nutripal.schemas import GateThresholds

REPO = Path(__file__).resolve().parents[1]
PASSES = ("pass1", "pass2", "pass3")
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".heic", ".heif"}
CONVERT_SUFFIXES = {".heic", ".heif"}

# What high-resolution vision models (Claude 4.7 and later) take in. The API shrinks anything
# bigger to fit both limits, so shrink it here first and upload only what the model will use.
MAX_EDGE = 2576
MAX_VISUAL_TOKENS = 4784
MAX_BYTES = 3_750_000  # re-encode anything bigger: base64 adds a third; the API caps images at 5 MB

# List prices in USD per million tokens (input, output) as of 2026-11; update when they change.
# --- finding meals ------------------------------------------------------------


@dataclass
class Meal:
    name: str
    photos: list[Path]
    notes: str = ""


def _is_photo(path: Path) -> bool:
    if not path.is_file() or path.name.startswith("."):
        return False
    return path.suffix.lower() in PHOTO_SUFFIXES


def _read_notes(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def discover_meals(folder: Path) -> list[Meal]:
    """Each photo directly in ``folder`` is a meal; each subfolder with photos is one meal."""
    meals = []
    for entry in sorted(folder.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            photos = sorted(p for p in entry.iterdir() if _is_photo(p))
            if photos:
                meals.append(Meal(entry.name, photos, _read_notes(entry / "notes.txt")))
        elif _is_photo(entry):
            meals.append(Meal(entry.stem, [entry], _read_notes(entry.with_suffix(".txt"))))
    return meals


# --- preparing photos ---------------------------------------------------------


def visual_tokens(width: int, height: int) -> int:
    return math.ceil(width / 28) * math.ceil(height / 28)


def fit_size(width: int, height: int) -> tuple[int, int]:
    """Largest aspect-preserving size within both vision limits; never upscales."""
    scale = min(1.0, MAX_EDGE / max(width, height))
    while True:
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        if visual_tokens(w, h) <= MAX_VISUAL_TOKENS:
            return w, h
        scale *= 0.99


def _pixel_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    fields = {}
    for line in out.splitlines()[1:]:  # the first line echoes the path
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return int(fields["pixelWidth"]), int(fields["pixelHeight"])


def prepare_photo(src: Path, dst: Path) -> tuple[Path, str]:
    """Return a file the API accepts (converted with sips if needed) and what was done."""
    width, height = _pixel_size(src)
    new_w, new_h = fit_size(width, height)
    resize = (new_w, new_h) != (width, height)
    convert = src.suffix.lower() in CONVERT_SUFFIXES or src.stat().st_size > MAX_BYTES
    if not (resize or convert):
        return src, f"{width}x{height}, {visual_tokens(width, height)} visual tokens"
    cmd = ["sips", "-s", "format", "jpeg", "-s", "formatOptions", "85"]
    if resize:
        cmd += ["-z", str(new_h), str(new_w)]
    subprocess.run(
        [*cmd, str(src), "--out", str(dst)], check=True, capture_output=True, text=True
    )
    kind = src.suffix.lower().lstrip(".")
    return dst, (
        f"{kind} {width}x{height} -> jpeg {new_w}x{new_h}, "
        f"{visual_tokens(new_w, new_h)} visual tokens"
    )


# --- recording usage ----------------------------------------------------------


@dataclass
class Call:
    model: str
    served_by: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    seconds: float
    text: str
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


class _Recorder:
    """Stands in for ``client.messages`` / ``client.beta.messages`` and logs each call."""

    def __init__(self, endpoint: Any, calls: list[Call]):
        self._endpoint = endpoint
        self._calls = calls

    def create(self, **kwargs: Any) -> Any:
        start = time.perf_counter()
        response = self._endpoint.create(**kwargs)
        tokens = Tokens.of(response.usage)
        self._calls.append(
            Call(
                model=kwargs["model"],
                served_by=response.model,
                stop_reason=response.stop_reason,
                input_tokens=tokens.input,
                output_tokens=tokens.output,
                seconds=round(time.perf_counter() - start, 1),
                text="".join(b.text for b in response.content if b.type == "text"),
                cache_write_tokens=tokens.cache_write_5m + tokens.cache_write_1h,
                cache_read_tokens=tokens.cache_read,
            )
        )
        return response


class RecordingClient:
    """Wraps an Anthropic client so every Messages call's usage and raw text are kept."""

    def __init__(self, client: Any):
        self.calls: list[Call] = []
        self.messages = _Recorder(client.messages, self.calls)
        self.beta = SimpleNamespace(messages=_Recorder(client.beta.messages, self.calls))


def cost_usd(calls: list[Call]) -> float | None:
    """Estimated cost at list prices; None if any model's price is unknown."""
    total = 0.0
    for call in calls:
        tokens = Tokens(
            input=call.input_tokens,
            output=call.output_tokens,
            cache_write_5m=call.cache_write_tokens,  # these runs only ever write 5-minute caches
            cache_read=call.cache_read_tokens,
        )
        cost = pricing.cost_usd(call.served_by, tokens)
        if cost is None:
            return None
        total += cost
    return total


# --- running and reporting ----------------------------------------------------


def models_used(settings: Settings) -> dict[str, str]:
    return {p: settings.model_for(p) for p in PASSES}


def _ask(question: str) -> str:
    try:
        return input(f"    ? {question}\n    > ").strip()
    except EOFError:  # replies piped in and used up: leave the rest unanswered
        print()
        return ""


def answer_in_terminal(clarifications: list[Any]) -> list[str] | None:
    """One reply per question, in order; a blank line leaves that question unanswered."""
    replies = [_ask(c.question) for c in clarifications]
    return replies if any(replies) else None


def summary_lines(analysis: Any) -> list[str]:
    """One line per item (grams, kcal range, USDA match), then totals and the gate's verdict."""
    portions = {item.id: item.portion for item in analysis.pass2.items}
    for index, added in enumerate(analysis.pass2.added_from_notes, start=1):
        portions[added.id or f"added_{index}"] = added.portion  # same ids as build_meal_report
    lines = []
    for item in analysis.report.items:
        p = portions.get(item.id)
        grams = f"{p.grams:.0f} g ({p.grams_low:.0f}-{p.grams_high:.0f})" if p else "? g"
        match = item.db_match.description if item.db_match else "no match"
        conf = "-" if item.match_confidence is None else f"{item.match_confidence:.2f}"
        lines.append(
            f"  {item.name[:24]:<24} {grams:<16} {item.kcal_point:>5.0f} kcal "
            f"({item.kcal_low:.0f}-{item.kcal_high:.0f})  USDA {conf}: {match[:44]}"
        )
    report, gate = analysis.report, analysis.gate
    totals = report.totals
    low, high = report.kcal_band
    lines.append(
        f"  TOTAL {report.total_kcal_point:.0f} kcal (band {low:.0f}-{high:.0f}); "
        f"protein {totals.get('protein', 0):.0f} g, carb {totals.get('carb', 0):.0f} g, "
        f"fat {totals.get('fat', 0):.0f} g"
    )
    lines.append(f"  gate: {gate.gate}" + ("" if gate.finalize else " (not final)"))
    lines += [f"    asks ({c.type}): {c.question}" for c in gate.clarifications]
    return lines


def run_meal(
    meal: Meal,
    photos: list[Path],
    *,
    settings: Settings,
    db: Any,
    cache: Any,
    client: Any,
    answer_fn: Any,
    max_rounds: int,
    thresholds: GateThresholds | None = None,
) -> dict[str, Any]:
    """Run one meal through analyze_meal, print a summary, and return everything as a dict."""
    recorder = RecordingClient(client)
    start = time.perf_counter()
    analysis, error = None, None
    try:
        analysis = analyze_meal(
            photos,
            meal.notes,
            db=db,
            cache=cache,
            answer_fn=answer_fn,
            max_rounds=max_rounds,
            thresholds=thresholds,
            settings=settings,
            client=recorder,
        )
    except Exception as exc:  # keep going with the next meal; the error is in the JSON
        error = f"{type(exc).__name__}: {exc}"
    seconds = round(time.perf_counter() - start, 1)
    cost = cost_usd(recorder.calls)
    tokens = {
        "input": sum(c.input_tokens for c in recorder.calls),
        "output": sum(c.output_tokens for c in recorder.calls),
    }
    for line in summary_lines(analysis) if analysis else []:
        print(line)
    if error:
        print(f"  ERROR {error}")
        if recorder.calls:
            print(f"  last model output: {recorder.calls[-1].text[:400]!r}")
    price = "cost unknown" if cost is None else f"~${cost:.3f}"
    print(
        f"  {len(recorder.calls)} model calls, {tokens['input']} in / {tokens['output']} out "
        f"tokens, {price}, {seconds}s"
    )
    return {
        "meal": meal.name,
        "photos": [str(p) for p in meal.photos],
        "notes": meal.notes,
        "models": models_used(settings),
        "error": error,
        "seconds": seconds,
        "cost_usd": cost,
        "tokens": tokens,
        "calls": [asdict(c) for c in recorder.calls],
        "result": analysis.model_dump(mode="json") if analysis else None,
    }


def brief(result: dict[str, Any]) -> dict[str, Any]:
    report = (result["result"] or {}).get("report") or {}
    gate = (result["result"] or {}).get("gate") or {}
    return {
        "meal": result["meal"],
        "kcal": report.get("total_kcal_point"),
        "kcal_band": report.get("kcal_band"),
        "gate": gate.get("gate"),
        "questions": [c["question"] for c in gate.get("clarifications", [])],
        "cost_usd": result["cost_usd"],
        "seconds": result["seconds"],
        "error": result["error"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Nutri Pal live on a folder of meal photos.")
    parser.add_argument("folder", type=Path, help="folder of meal photos (layout: see this file)")
    parser.add_argument("--dry-run", action="store_true", help="check the folder; no API calls")
    parser.add_argument("--only", metavar="NAME", help="run only the meal with this name")
    parser.add_argument("--interactive", action="store_true", help="answer the gate's questions")
    parser.add_argument("--max-rounds", type=int, default=2, help="clarification rounds per meal")
    parser.add_argument(
        "--track-protein",
        action="store_true",
        help="gate on protein too, as for a user who tracks it (10 g per item, 20 g per meal)",
    )
    args = parser.parse_args(argv)

    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f"not a folder: {folder}")
    meals = [m for m in discover_meals(folder) if args.only in (None, m.name)]
    if not meals:
        parser.error(f"no matching meal photos in {folder}")

    os.chdir(REPO)  # .env, the nutrition cache and .cache/runs all live in the repo
    settings = get_settings()
    print(f"{len(meals)} meal(s) from {folder}")
    print(f"models: {models_used(settings)}; refusal fallback: {settings.refusal_fallback}")

    run_dir = REPO / ".cache" / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    db = cache = client = None
    if not args.dry_run:
        db, cache = default_db_and_cache()
        client = make_client(settings)
        run_dir.mkdir(parents=True, exist_ok=True)
    answer_fn = answer_in_terminal if args.interactive else None

    results = []
    with tempfile.TemporaryDirectory(prefix="nutripal-photos-") as tmp:
        for index, meal in enumerate(meals, start=1):
            print(f"\n== {index}. {meal.name} ({len(meal.photos)} photo(s))")
            print(f"  notes: {meal.notes or '(none)'}")
            try:
                prepared = []
                for n, photo in enumerate(meal.photos, start=1):
                    path, how = prepare_photo(photo, Path(tmp) / f"{index:02d}-{n}.jpg")
                    prepared.append(path)
                    print(f"  {photo.name}: {how}")
            except subprocess.CalledProcessError as exc:
                print(f"  skipped: sips could not read a photo: {exc.stderr.strip()}")
                continue
            if args.dry_run:
                continue
            result = run_meal(
                meal,
                prepared,
                settings=settings,
                db=db,
                cache=cache,
                client=client,
                answer_fn=answer_fn,
                max_rounds=args.max_rounds,
                thresholds=GateThresholds.for_protein_tracking() if args.track_protein else None,
            )
            slug = re.sub(r"[^A-Za-z0-9._-]+", "-", meal.name)
            (run_dir / f"{index:02d}-{slug}.json").write_text(json.dumps(result, indent=2))
            results.append(result)

    if args.dry_run:
        print("\ndry run: no API calls made")
        return 0
    briefs = [brief(r) for r in results]
    (run_dir / "summary.json").write_text(json.dumps(briefs, indent=2))
    failed = [b["meal"] for b in briefs if b["error"]]
    total = sum(b["cost_usd"] or 0 for b in briefs)
    print(f"\n{len(briefs) - len(failed)}/{len(briefs)} meals OK, ~${total:.3f} total")
    if failed:
        print(f"failed: {', '.join(failed)}")
    print(f"results: {run_dir.relative_to(REPO)}/")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""Benchmark the photo pipeline on Nutrition5k (TRACKING.md step 4).

Measures how far Pass 1's portion estimates land from weighed ground truth, the calorie and
macro error after the USDA layer, and whether Pass 1's uncertainty (portion_confidence, gram
ranges) tracks its real error - if it doesn't, the clarification gate is cosmetic. The metrics
are documented in ``nutripal.benchmark.scoring``.

    # 1. download the metadata and the first 20 test photos (~11 MB) into ~/data/nutrition5k
    .venv/bin/python scripts/benchmark_nutrition5k.py fetch --limit 20
    # 2. see what would run and what it would cost; no API calls
    .venv/bin/python scripts/benchmark_nutrition5k.py run --limit 20 --dry-run
    # 3. run: Pass 1 on Claude is billed (stops at --budget); USDA lookups are free and cached
    .venv/bin/python scripts/benchmark_nutrition5k.py run --limit 20

Several photos per meal: ``--side A,C`` adds a still from two of each plate's side-angle videos
to its overhead photo. Taking the stills needs PyAV (``pip install -e ".[benchmark]"``). To
compare with the overhead photo alone on exactly the same plates:

    .venv/bin/python scripts/benchmark_nutrition5k.py fetch --limit 100 --side A,C
    .venv/bin/python scripts/benchmark_nutrition5k.py run --limit 100 --plates-with-side A,C
    .venv/bin/python scripts/benchmark_nutrition5k.py run --limit 100 --side A,C
    .venv/bin/python scripts/benchmark_nutrition5k.py compare <first run> <second run>

Plates come in a fixed shuffled order of the split (``--seed``), so a bigger ``--limit``
extends a smaller one. Every Pass 1 result is saved under a fingerprint of the model, prompts,
schema and photos, and reused while they stay the same: re-running only pays for new plates.
Results go to ``.cache/benchmarks/nutrition5k/`` (gitignored). Reads ANTHROPIC_API_KEY and
USDA_FDC_API_KEY from the repo's .env. Nutrition5k is licensed CC BY 4.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from run_meals import RecordingClient, cost_usd  # same folder: shared usage recording

from nutripal.benchmark import nutrition5k as n5k
from nutripal.benchmark.scoring import (
    DishScore,
    baseline_means,
    compare_runs,
    format_comparison,
    format_report,
    pass1_without_notes,
    predictions_csv,
    score_dish,
    summarize,
)
from nutripal.config import Settings, get_settings
from nutripal.model import make_client, pass1_request, run_pass1
from nutripal.nutrition import build_meal_report, default_db_and_cache
from nutripal.schemas import Pass1Output

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / ".cache" / "benchmarks" / "nutrition5k"
DEFAULT_DATA_DIR = Path("~/data/nutrition5k")
# Pass 1 on one 640x480 photo: ~2k input and ~0.5-1k output tokens. An upper-end estimate at
# claude-opus-5-5 list prices; the real cost of every call is recorded.
EST_USD_PER_DISH = 0.025
EST_USD_PER_SIDE_PHOTO = 0.003  # a 640x360 still: ~300 more input tokens, a little more output


def cameras(value: str) -> tuple[str, ...]:
    """argparse type for a list of side cameras such as "A,C"."""
    try:
        return n5k.parse_cameras(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def pass1_fingerprint(settings: Settings, side: tuple[str, ...] = ()) -> str:
    """Changes whenever anything Pass 1 is sent changes, so stale results aren't reused.

    Hashes the request Pass 1 would send (model, effort, prompts, output schema, photo labels),
    with empty photos in place of the real ones, plus how the side stills are made. Only
    ``max_tokens`` is left out: raising the cap doesn't change a finished answer.
    """
    blank = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}
    request = pass1_request([blank] * (1 + len(side)), settings=settings)
    request.pop("max_tokens")
    parts: dict[str, Any] = {"request": request}
    if side:
        parts["side"] = {
            "cameras": list(side),
            "frame": 0,
            "width": n5k.SIDE_STILL_WIDTH,
            "jpeg_quality": n5k.JPEG_QUALITY,
        }
    blob = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def cmd_fetch(args: argparse.Namespace) -> int:
    data_dir = args.data_dir.expanduser()
    with httpx.Client(timeout=60.0) as client:
        for path in (*n5k.DISH_METADATA, *n5k.SPLITS.values()):
            print(f"{n5k.download(path, data_dir, client):<10} {path}")
        order = n5k.shuffled(n5k.read_ids(data_dir / n5k.SPLITS[args.split]), args.seed)
        photos: Counter[str] = Counter()
        stills: Counter[str] = Counter()
        ready = 0
        for dish_id in order:
            if ready == args.limit:
                break
            if dish_id in n5k.BAD_LABELS:
                continue
            outcome = n5k.download(n5k.overhead_rgb(dish_id), data_dir, client)
            photos[outcome] += 1
            if outcome == "missing":
                continue
            complete = True
            for camera in args.side:
                result = n5k.ensure_side_still(dish_id, camera, data_dir, client)
                stills[result] += 1
                if result in ("missing", "incomplete"):
                    complete = False
                    break
            ready += complete
    size = sum(f.stat().st_size for f in data_dir.rglob("*") if f.is_file())
    side = f"; side stills ({', '.join(args.side)}): {dict(stills)}" if args.side else ""
    print(f"plates ready: {ready} of {args.limit}; overhead photos: {dict(photos)}{side}; "
          f"{data_dir} holds {size / 1e6:.1f} MB")
    return 0 if ready == args.limit else 1


def cmd_run(args: argparse.Namespace) -> int:
    settings = get_settings()
    data_dir = args.data_dir.expanduser()
    dishes, problems = n5k.load_dishes(data_dir)
    if problems:
        print(f"skipped {len(problems)} unreadable metadata rows, e.g. {problems[0]}")
    needs = tuple(dict.fromkeys(args.side + args.plates_with_side))
    picked, excluded = n5k.pick_plates(data_dir, args.split, args.seed, args.limit, dishes, needs)
    for dish_id in excluded:
        print(f"excluded {dish_id}: {n5k.BAD_LABELS[dish_id]}")
    if len(picked) < args.limit:
        side = f" --side {','.join(needs)}" if needs else ""
        print(f"only {len(picked)} of {args.limit} plates have their photos here; "
              f"run `fetch --limit {args.limit}{side}` first")

    photos = "overhead" + (f" + side {', '.join(args.side)}" if args.side else "")
    if needs and not args.side:
        photos += f" (only plates with side {', '.join(needs)} stills)"
    est_per_dish = EST_USD_PER_DISH + EST_USD_PER_SIDE_PHOTO * len(args.side)
    model = settings.model_for("pass1")
    pass1_dir = OUT_ROOT / "pass1" / pass1_fingerprint(settings, args.side)
    to_run = [d for d in picked if not (pass1_dir / f"{d}.json").exists()]
    print(f"{len(picked)} plates ({args.split} split, seed {args.seed}), photos: {photos}; "
          f"Pass 1 on {model}: {len(picked) - len(to_run)} saved results reused, "
          f"{len(to_run)} new calls, est. ${len(to_run) * est_per_dish:.2f} "
          f"(budget ${args.budget:.2f})")
    if args.dry_run or not picked:
        return 0

    pass1_dir.mkdir(parents=True, exist_ok=True)
    label = f"-side-{''.join(args.side)}" if args.side else ""
    run_dir = OUT_ROOT / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + label)
    run_dir.mkdir(parents=True)
    client = RecordingClient(make_client(settings))
    db, cache = default_db_and_cache()

    scores, failures = [], []
    spent = cost_of_results = 0.0
    new_calls = 0
    start = time.perf_counter()
    for index, dish_id in enumerate(picked, start=1):
        saved = pass1_dir / f"{dish_id}.json"
        if saved.exists():
            record = json.loads(saved.read_text())
        else:
            per_dish = max(est_per_dish, spent / new_calls) if new_calls else est_per_dish
            if spent + per_dish > args.budget:
                print(f"stopping before {dish_id}: the next plate could pass the "
                      f"${args.budget:.2f} budget (spent ${spent:.2f})")
                break
            images = [
                data_dir / n5k.overhead_rgb(dish_id),
                *(data_dir / n5k.side_still(dish_id, camera) for camera in args.side),
            ]
            before = len(client.calls)
            began = time.perf_counter()
            try:
                pass1 = run_pass1(images, settings=settings, client=client)
            except Exception as exc:  # one bad plate shouldn't end the run
                spent += cost_usd(client.calls[before:]) or 0.0
                new_calls += 1
                failures.append({"dish_id": dish_id, "stage": "pass1",
                                 "error": f"{type(exc).__name__}: {exc}"[:300]})
                print(f"[{index}/{len(picked)}] {dish_id}  Pass 1 failed: {failures[-1]['error']}")
                continue
            calls = client.calls[before:]
            cost = cost_usd(calls)
            spent += cost or 0.0
            new_calls += 1
            record = {
                "dish_id": dish_id,
                "model": model,
                "photos": [str(image.relative_to(data_dir)) for image in images],
                "pass1": pass1.model_dump(mode="json"),
                "cost_usd": cost,
                "seconds": round(time.perf_counter() - began, 1),
                "calls": [{k: v for k, v in asdict(c).items() if k != "text"} for c in calls],
            }
            saved.write_text(json.dumps(record, indent=2))

        pass1 = Pass1Output.model_validate(record["pass1"])
        cost_of_results += record.get("cost_usd") or 0.0
        try:
            report = build_meal_report(pass1_without_notes(pass1), db=db, cache=cache)
        except Exception as exc:  # e.g. a USDA outage: keep the paid Pass 1 result, skip scoring
            failures.append({"dish_id": dish_id, "stage": "usda",
                             "error": f"{type(exc).__name__}: {exc}"[:300]})
            print(f"[{index}/{len(picked)}] {dish_id}  USDA lookup failed: {failures[-1]['error']}")
            continue
        score = score_dish(dishes[dish_id], pass1, report)
        scores.append(score)
        print(f"[{index}/{len(picked)}] {dish_id}  predicted {score.predicted['mass']:.0f} g, "
              f"{score.predicted['kcal']:.0f} kcal | true {score.true['mass']:.0f} g, "
              f"{score.true['kcal']:.0f} kcal")

    train_ids = n5k.read_ids(data_dir / n5k.SPLITS["train"])
    summary = summarize(scores, baseline=baseline_means(dishes, train_ids))
    meta = {
        "split": args.split,
        "seed": args.seed,
        "limit": args.limit,
        "model": model,
        "photos": photos,
        "side": list(args.side),
        "plates_with_side": list(needs),
        "pass1_fingerprint": pass1_dir.name,
        "plates_picked": len(picked),
        "cost_usd": round(cost_of_results, 4),
        "spent_usd": round(spent, 4),
        "seconds": round(time.perf_counter() - start, 1),
        "failures": failures,
        "excluded": [{"dish_id": d, "reason": n5k.BAD_LABELS[d]} for d in excluded],
    }
    (run_dir / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    (run_dir / "scores.jsonl").write_text("".join(json.dumps(s.to_dict()) + "\n" for s in scores))
    (run_dir / "predictions.csv").write_text(predictions_csv(scores))
    report_md = format_report(summary, meta, scores)
    (run_dir / "report.md").write_text(report_md)
    print()
    print(report_md)
    print(f"saved to {run_dir.relative_to(REPO)}")
    return 0 if scores else 1


def find_run(value: str) -> Path:
    """A run folder, given as a path or as its name under the runs folder."""
    path = Path(value).expanduser()
    if not path.is_dir():
        path = OUT_ROOT / "runs" / value
    if not (path / "scores.jsonl").exists():
        raise SystemExit(f"no run at {value!r}: {path} has no scores.jsonl")
    return path


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[DishScore]]:
    meta = json.loads((run_dir / "summary.json").read_text())["meta"]
    lines = (run_dir / "scores.jsonl").read_text().splitlines()
    return meta, [DishScore.from_dict(json.loads(line)) for line in lines if line.strip()]


def cmd_compare(args: argparse.Namespace) -> int:
    dir_a, dir_b = find_run(args.run_a), find_run(args.run_b)
    (meta_a, scores_a), (meta_b, scores_b) = load_run(dir_a), load_run(dir_b)
    for key in ("model", "split", "seed"):
        if meta_a.get(key) != meta_b.get(key):
            print(f"note: the runs differ in {key}: {meta_a.get(key)} vs {meta_b.get(key)}")
    result = compare_runs(scores_a, scores_b)
    text = format_comparison(
        result,
        f"{meta_a.get('photos', 'overhead')}, run {dir_a.name}",
        f"{meta_b.get('photos', 'overhead')}, run {dir_b.name}",
    )
    out = OUT_ROOT / "comparisons" / f"{dir_a.name}_vs_{dir_b.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"saved to {out.relative_to(REPO)}")
    return 0 if result["shared"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, helptext in (("fetch", "download metadata and photos"), ("run", "run and score")):
        cmd = sub.add_parser(name, help=helptext)
        cmd.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        cmd.add_argument("--split", choices=sorted(n5k.SPLITS), default="test")
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--limit", type=int, default=20, help="number of plates")
        cmd.add_argument(
            "--side",
            type=cameras,
            default=(),
            metavar="CAMERAS",
            help="side cameras whose stills join the overhead photo, e.g. A,C",
        )
    run = sub.choices["run"]
    run.add_argument("--dry-run", action="store_true", help="show the plan; no API calls")
    run.add_argument("--budget", type=float, default=1.0, help="max USD of new model calls")
    run.add_argument(
        "--plates-with-side",
        type=cameras,
        default=(),
        metavar="CAMERAS",
        help="only plates that have these side stills, without sending them "
        "(the overhead-only side of a comparison)",
    )
    compare = sub.add_parser("compare", help="compare two runs on the plates they share")
    compare.add_argument("run_a", help="a run folder, or its name under the runs folder")
    compare.add_argument("run_b", help="the run to compare it with")
    args = parser.parse_args(argv)
    return {"fetch": cmd_fetch, "run": cmd_run, "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

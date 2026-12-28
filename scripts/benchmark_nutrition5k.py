"""Benchmark the photo pipeline on Nutrition5k (TRACKING.md step 4).

Measures how far Pass 1's portion estimates land from weighed ground truth, the calorie and
macro error after the USDA layer, and whether Pass 1's uncertainty (portion_confidence, gram
ranges) tracks its real error - if it doesn't, the clarification gate is cosmetic. The metrics
are documented in ``nutripal.benchmark.scoring``.

    # 1. download the metadata and the first 20 test photos (~11 MB) into ~/data/nutrition5k
    .venv/bin/python scripts/benchmark_nutrition5k.py fetch --limit 20
    # 2. see what would run and what it would cost; no API calls
    .venv/bin/python scripts/benchmark_nutrition5k.py run --limit 20 --dry-run
    # 3. run: Pass 1 goes to Claude as a batch, billed at half price and capped by --budget;
    #    USDA lookups are free and cached
    .venv/bin/python scripts/benchmark_nutrition5k.py run --limit 20

A batch usually finishes within an hour (at most 24). ``run`` waits for it, then scores; if
interrupted, the same command picks the submitted batch up again instead of paying twice.
``--no-batch`` calls the API one plate at a time at full price, with the refusal fallback.
``--prompt pilot`` sends Pass 1 exactly as the pilot did, to compare the current prompt with it.

Several photos per meal: ``--side A,C`` adds a still from two of each plate's side-angle videos
to its overhead photo. Taking the stills needs PyAV (``pip install -e ".[benchmark]"``). To
compare with the overhead photo alone on exactly the same plates:

    .venv/bin/python scripts/benchmark_nutrition5k.py fetch --limit 100 --side A,C
    .venv/bin/python scripts/benchmark_nutrition5k.py run --limit 100 --plates-with-side A,C
    .venv/bin/python scripts/benchmark_nutrition5k.py run --limit 100 --side A,C
    .venv/bin/python scripts/benchmark_nutrition5k.py compare <first run> <second run>

Plates come in a fixed shuffled order of the split (``--seed``), so a bigger ``--limit``
extends a smaller one. Every Pass 1 result is saved under a fingerprint of everything Pass 1 is
sent, and reused while that stays the same: re-running only pays for new plates.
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
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from run_meals import RecordingClient, cost_usd  # same folder: shared usage recording

from nutripal.benchmark import batch
from nutripal.benchmark import nutrition5k as n5k
from nutripal.benchmark.pilot_prompt import pilot_fingerprint, pilot_request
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
from nutripal.model import make_client, parse_output, pass1_request, pricing, run_request
from nutripal.nutrition import build_meal_report, default_db_and_cache
from nutripal.schemas import Pass1Output

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / ".cache" / "benchmarks" / "nutrition5k"
DEFAULT_DATA_DIR = Path("~/data/nutrition5k")
# Upper-end estimates at claude-opus-5-5 list prices; batches cost half. The real cost of every
# call is recorded. The pilot's prompt used 3.1k input and ~0.64k output tokens per plate
# ($0.025); the current prompt is ~1k input tokens longer.
EST_USD_PER_DISH = 0.035
EST_USD_PER_PILOT_DISH = 0.030
EST_USD_PER_SIDE_PHOTO = 0.003  # a 640x360 still: ~300 more input tokens, a little more output
PENDING_FILE = "pending-batches.json"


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


@dataclass(frozen=True)
class Arm:
    """Which Pass 1 a run measures: today's prompt, or the pilot's frozen one."""

    name: str
    fingerprint: str
    est_usd_per_dish: float  # at list price
    request: Callable[[list[Any], bool], dict[str, Any]]  # (photos, cache the system prompt)


def make_arm(prompt: str, settings: Settings, side: tuple[str, ...]) -> Arm:
    model = settings.model_for("pass1")
    if prompt == "pilot":
        if side:
            raise SystemExit("--prompt pilot sends the overhead photo only, as the pilot did")

        def pilot(images: list[Any], cache: bool) -> dict[str, Any]:
            request = pilot_request(images, model=model, max_tokens=settings.max_tokens)
            if cache:  # the same text, marked as a cache prefix; the answer doesn't change
                text = request["system"]
                request["system"] = [
                    {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
                ]
            return request

        return Arm("pilot", pilot_fingerprint(model), EST_USD_PER_PILOT_DISH, pilot)

    def current(images: list[Any], cache: bool) -> dict[str, Any]:
        return pass1_request(images, settings=settings, cache_system=cache)

    estimate = EST_USD_PER_DISH + EST_USD_PER_SIDE_PHOTO * len(side)
    return Arm("current", pass1_fingerprint(settings, side), estimate, current)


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
    arm = make_arm(args.prompt, settings, args.side)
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
    model = settings.model_for("pass1")
    pass1_dir = OUT_ROOT / "pass1" / arm.fingerprint
    pending = batch.PendingBatches(pass1_dir / PENDING_FILE)
    waiting = pending.custom_ids()
    saved = {d for d in picked if (pass1_dir / f"{d}.json").exists()}
    to_run = [d for d in picked if d not in saved and d not in waiting]
    est_per_dish = arm.est_usd_per_dish * (pricing.BATCH_DISCOUNT if args.batch else 1.0)
    how = "in a batch (half price)" if args.batch else "one call at a time"
    print(f"{len(picked)} plates ({args.split} split, seed {args.seed}), photos: {photos}; "
          f"Pass 1 ({arm.name} prompt) on {model}: {len(saved)} saved results reused, "
          f"{len(waiting & set(picked))} waiting in a submitted batch, {len(to_run)} new {how}, "
          f"est. ${len(to_run) * est_per_dish:.2f} (budget ${args.budget:.2f})")
    if args.dry_run or not picked:
        return 0

    pass1_dir.mkdir(parents=True, exist_ok=True)
    client = make_client(settings)

    def images_of(dish_id: str) -> list[Path]:
        return [
            data_dir / n5k.overhead_rgb(dish_id),
            *(data_dir / n5k.side_still(dish_id, camera) for camera in args.side),
        ]

    def record_of(dish_id: str, pass1: Pass1Output, calls: list[dict[str, Any]], cost: float | None,
                  **extra: Any) -> dict[str, Any]:
        return {
            "dish_id": dish_id,
            "model": model,
            "prompt": arm.name,
            "photos": [str(image.relative_to(data_dir)) for image in images_of(dish_id)],
            "pass1": pass1.model_dump(mode="json"),
            "cost_usd": cost,
            "calls": calls,
            **extra,
        }

    if args.batch:
        failures, spent = run_batched(
            arm, to_run, images_of, record_of, pass1_dir, pending, client, settings,
            est_per_dish, args,
        )
        still = pending.custom_ids() & set(picked)
        if still:
            print(f"{len(still)} plates are still in a batch; rerun the same command to collect "
                  "and score them")
            return 0
    else:
        failures, spent = run_one_by_one(
            arm, to_run, images_of, record_of, pass1_dir, client, settings, est_per_dish, args
        )

    label = (f"-side-{''.join(args.side)}" if args.side else "") + (
        "-pilot" if arm.name == "pilot" else ""
    )
    run_dir = OUT_ROOT / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + label)
    run_dir.mkdir(parents=True)
    db, cache = default_db_and_cache()
    scores = []
    cost_of_results = 0.0
    start = time.perf_counter()
    for index, dish_id in enumerate(picked, start=1):
        saved_path = pass1_dir / f"{dish_id}.json"
        if not saved_path.exists():
            continue  # failed or over budget; its failure, if any, is listed
        record = json.loads(saved_path.read_text())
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
        "prompt": arm.name,
        "effort": settings.effort_for("pass1") if arm.name == "current" else None,
        "batch": args.batch,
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


def run_batched(
    arm: Arm,
    to_run: list[str],
    images_of: Callable[[str], list[Path]],
    record_of: Callable[..., dict[str, Any]],
    pass1_dir: Path,
    pending: batch.PendingBatches,
    client: Any,
    settings: Settings,
    est_per_dish: float,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float]:
    """Submit the new plates as batches, then wait for every pending batch and save its results.

    Returns the failures and what the collected results cost. Batches still running when
    ``--wait-minutes`` runs out stay pending for the next run.
    """
    affordable = int(args.budget // est_per_dish) if est_per_dish > 0 else len(to_run)
    if len(to_run) > affordable:
        print(f"submitting {affordable} of {len(to_run)} new plates: the rest could pass the "
              f"${args.budget:.2f} budget")
        to_run = to_run[:affordable]
    if to_run:
        requests = {dish_id: arm.request(images_of(dish_id), True) for dish_id in to_run}
        ids = batch.submit_all(client, pending, requests, prompt=arm.name,
                               model=settings.model_for("pass1"), max_tokens=settings.max_tokens)
        print(f"submitted {len(to_run)} plates in batch {', '.join(ids)}; results usually take "
              "minutes to an hour (at most 24 hours). Interrupting is safe: rerun the same "
              "command to collect them.")

    failures: list[dict[str, Any]] = []
    spent = 0.0

    def handle(entry: dict[str, Any], result: batch.BatchResult) -> None:
        nonlocal spent
        dish_id = result.custom_id
        if result.message is None:  # errored, canceled or expired: not billed
            failures.append({"dish_id": dish_id, "stage": "pass1", "error": result.error})
            print(f"{dish_id}  Pass 1 failed in the batch: {result.error}")
            return
        message = result.message
        tokens = pricing.Tokens.of(message.usage)
        cost = pricing.cost_usd(message.model, tokens, batch=True)
        spent += cost or 0.0
        try:
            pass1 = parse_output(message, Pass1Output, model=entry["model"],
                                 max_tokens=entry["max_tokens"])
        except Exception as exc:  # a refusal, max_tokens, or output that doesn't validate
            failures.append({"dish_id": dish_id, "stage": "pass1",
                             "error": f"{type(exc).__name__}: {exc}"[:300]})
            print(f"{dish_id}  Pass 1 failed: {failures[-1]['error']}")
            return
        call = {"model": entry["model"], "served_by": message.model,
                "stop_reason": message.stop_reason, **tokens.as_dict()}
        record = record_of(dish_id, pass1, [call], cost, batch_id=entry["id"])
        (pass1_dir / f"{dish_id}.json").write_text(json.dumps(record, indent=2))

    last: dict[str, tuple[Any, ...]] = {}

    def progress(status: Any) -> None:
        counts = status.request_counts
        now = (status.processing_status, counts.succeeded, counts.errored, counts.processing)
        if last.get(status.id) != now:  # only when something changed
            last[status.id] = now
            print(f"  batch {status.id}: {status.processing_status}, {counts.succeeded} done, "
                  f"{counts.errored} errored, {counts.processing} processing")

    timeout = args.wait_minutes * 60 if args.wait_minutes is not None else None
    running, gone = batch.collect_pending(client, pending, handle, poll_seconds=args.poll_seconds,
                                          timeout_seconds=timeout, on_poll=progress)
    for batch_id in gone:
        print(f"batch {batch_id} is gone from the API (results are kept 29 days); "
              "rerunning submits its plates again")
    if any(f["stage"] == "pass1" for f in failures):
        print("rerunning submits the failed plates again; with --no-batch, a refusal falls back "
              "to another model")
    return failures, spent


def run_one_by_one(
    arm: Arm,
    to_run: list[str],
    images_of: Callable[[str], list[Path]],
    record_of: Callable[..., dict[str, Any]],
    pass1_dir: Path,
    client: Any,
    settings: Settings,
    est_per_dish: float,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float]:
    """Call Pass 1 for each new plate in turn at list price, stopping before the budget."""
    recorder = RecordingClient(client)
    failures: list[dict[str, Any]] = []
    spent = 0.0
    for index, dish_id in enumerate(to_run, start=1):
        per_dish = max(est_per_dish, spent / (index - 1)) if index > 1 else est_per_dish
        if spent + per_dish > args.budget:
            print(f"stopping before {dish_id}: the next plate could pass the "
                  f"${args.budget:.2f} budget (spent ${spent:.2f})")
            break
        before = len(recorder.calls)
        began = time.perf_counter()
        try:
            pass1 = run_request(arm.request(images_of(dish_id), False), Pass1Output,
                                client=recorder, settings=settings)
        except Exception as exc:  # one bad plate shouldn't end the run
            spent += cost_usd(recorder.calls[before:]) or 0.0
            failures.append({"dish_id": dish_id, "stage": "pass1",
                             "error": f"{type(exc).__name__}: {exc}"[:300]})
            print(f"[{index}/{len(to_run)}] {dish_id}  Pass 1 failed: {failures[-1]['error']}")
            continue
        calls = recorder.calls[before:]
        cost = cost_usd(calls)
        spent += cost or 0.0
        record = record_of(
            dish_id,
            pass1,
            [{k: v for k, v in asdict(c).items() if k != "text"} for c in calls],
            cost,
            seconds=round(time.perf_counter() - began, 1),
        )
        (pass1_dir / f"{dish_id}.json").write_text(json.dumps(record, indent=2))
    return failures, spent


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
        "--no-batch",
        dest="batch",
        action="store_false",
        help="call the API one plate at a time, at full price (refusals fall back to another "
        "model); the default submits a batch at half price",
    )
    run.add_argument(
        "--prompt",
        choices=("current", "pilot"),
        default="current",
        help="Pass 1 as it is now, or exactly as the pilot sent it (overhead photo only)",
    )
    run.add_argument("--poll-seconds", type=float, default=60.0, help="batch status interval")
    run.add_argument(
        "--wait-minutes",
        type=float,
        default=None,
        help="stop waiting for a batch after this long; it stays pending for the next run",
    )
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

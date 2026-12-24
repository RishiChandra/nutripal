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

Plates come in a fixed shuffled order of the split (``--seed``), so a bigger ``--limit``
extends a smaller one. Every Pass 1 result is saved under a fingerprint of the model, prompts
and schema, and reused while they stay the same: re-running only pays for new plates.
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
    baseline_means,
    format_report,
    pass1_without_notes,
    predictions_csv,
    score_dish,
    summarize,
)
from nutripal.config import get_settings
from nutripal.model import make_client, prompts, run_pass1
from nutripal.nutrition import build_meal_report, default_db_and_cache
from nutripal.schemas import Pass1Output

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / ".cache" / "benchmarks" / "nutrition5k"
DEFAULT_DATA_DIR = Path("~/data/nutrition5k")
# Pass 1 on one 640x480 photo: ~2k input and ~0.5-1k output tokens. An upper-end estimate at
# claude-opus-5-5 list prices; the real cost of every call is recorded.
EST_USD_PER_DISH = 0.025


def pass1_fingerprint(model: str) -> str:
    """Changes whenever Pass 1's model, prompts or schema change, so stale results aren't reused."""
    blob = json.dumps(
        [model, prompts.PASS1_SYSTEM, prompts.PASS1_USER, Pass1Output.model_json_schema()],
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def pick(
    data_dir: Path, split: str, seed: int, limit: int, dishes: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """The first ``limit`` plates of the split's fixed order with ground truth and a photo,
    and the known mislabeled plates passed over on the way."""
    picked, excluded = [], []
    for dish_id in n5k.shuffled(n5k.read_ids(data_dir / n5k.SPLITS[split]), seed):
        if len(picked) == limit:
            break
        if dish_id in n5k.BAD_LABELS:
            excluded.append(dish_id)
        elif dish_id in dishes and (data_dir / n5k.overhead_rgb(dish_id)).exists():
            picked.append(dish_id)
    return picked, excluded


def cmd_fetch(args: argparse.Namespace) -> int:
    data_dir = args.data_dir.expanduser()
    with httpx.Client(timeout=60.0) as client:
        for path in (*n5k.DISH_METADATA, *n5k.SPLITS.values()):
            print(f"{n5k.download(path, data_dir, client):<10} {path}")
        order = n5k.shuffled(n5k.read_ids(data_dir / n5k.SPLITS[args.split]), args.seed)
        outcomes: Counter[str] = Counter()
        ready = 0
        for dish_id in order:
            if ready == args.limit:
                break
            if dish_id in n5k.BAD_LABELS:
                continue
            outcome = n5k.download(n5k.overhead_rgb(dish_id), data_dir, client)
            outcomes[outcome] += 1
            ready += outcome != "missing"
    size = sum(f.stat().st_size for f in data_dir.rglob("*") if f.is_file())
    print(f"photos ready: {ready} of {args.limit} ({dict(outcomes)}); {data_dir} holds "
          f"{size / 1e6:.1f} MB")
    return 0 if ready == args.limit else 1


def cmd_run(args: argparse.Namespace) -> int:
    settings = get_settings()
    data_dir = args.data_dir.expanduser()
    dishes, problems = n5k.load_dishes(data_dir)
    if problems:
        print(f"skipped {len(problems)} unreadable metadata rows, e.g. {problems[0]}")
    picked, excluded = pick(data_dir, args.split, args.seed, args.limit, dishes)
    for dish_id in excluded:
        print(f"excluded {dish_id}: {n5k.BAD_LABELS[dish_id]}")
    if len(picked) < args.limit:
        print(f"only {len(picked)} of {args.limit} plates have a local photo; "
              f"run `fetch --limit {args.limit}` first")

    model = settings.model_for("pass1")
    pass1_dir = OUT_ROOT / "pass1" / pass1_fingerprint(model)
    to_run = [d for d in picked if not (pass1_dir / f"{d}.json").exists()]
    print(f"{len(picked)} plates ({args.split} split, seed {args.seed}); Pass 1 on {model}: "
          f"{len(picked) - len(to_run)} saved results reused, {len(to_run)} new calls, "
          f"est. ${len(to_run) * EST_USD_PER_DISH:.2f} (budget ${args.budget:.2f})")
    if args.dry_run or not picked:
        return 0

    pass1_dir.mkdir(parents=True, exist_ok=True)
    run_dir = OUT_ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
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
            per_dish = max(EST_USD_PER_DISH, spent / new_calls) if new_calls else EST_USD_PER_DISH
            if spent + per_dish > args.budget:
                print(f"stopping before {dish_id}: the next plate could pass the "
                      f"${args.budget:.2f} budget (spent ${spent:.2f})")
                break
            before = len(client.calls)
            began = time.perf_counter()
            try:
                pass1 = run_pass1(
                    [data_dir / n5k.overhead_rgb(dish_id)], settings=settings, client=client
                )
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, helptext in (("fetch", "download metadata and photos"), ("run", "run and score")):
        cmd = sub.add_parser(name, help=helptext)
        cmd.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
        cmd.add_argument("--split", choices=sorted(n5k.SPLITS), default="test")
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--limit", type=int, default=20, help="number of plates")
    run = sub.choices["run"]
    run.add_argument("--dry-run", action="store_true", help="show the plan; no API calls")
    run.add_argument("--budget", type=float, default=1.0, help="max USD of new model calls")
    args = parser.parse_args(argv)
    return cmd_fetch(args) if args.command == "fetch" else cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())

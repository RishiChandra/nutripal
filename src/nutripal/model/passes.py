"""One function per pass: picks the per-pass model from ``Settings`` and runs it.

    run_pass1(images)                 -> Pass1Output   (blind vision; photos only)
    run_pass2(estimate_json, notes)   -> Pass2Output   (reconcile; no photos re-sent)
    run_pass3(report[, thresholds])   -> GateOutput    (clarification gate)

Each pass's model is independently configurable via ``PASS1_MODEL`` / ``PASS2_MODEL`` /
``PASS3_MODEL`` (falling back to ``DEFAULT_MODEL``). The deterministic layer runs *between*
these calls - see :mod:`nutripal.nutrition`.
"""
from __future__ import annotations

from typing import Any

from nutripal.config import Settings, get_settings
from nutripal.schemas import GateOutput, GateThresholds, MealReport, Pass1Output, Pass2Output

from . import prompts
from .runner import run_pass


def run_pass1(
    images: list[Any],
    *,
    user: str | None = None,
    settings: Settings | None = None,
    client: Any | None = None,
) -> Pass1Output:
    settings = settings or get_settings()
    return run_pass(
        model=settings.model_for("pass1"),
        system=prompts.PASS1_SYSTEM,
        user=user or prompts.PASS1_USER,
        schema=Pass1Output,
        images=images,
        client=client,
        settings=settings,
    )


def run_pass2(
    visual_estimate_json: str,
    user_notes: str,
    *,
    settings: Settings | None = None,
    client: Any | None = None,
) -> Pass2Output:
    settings = settings or get_settings()
    return run_pass(
        model=settings.model_for("pass2"),
        system=prompts.PASS2_SYSTEM,
        user=prompts.pass2_user(visual_estimate_json, user_notes),
        schema=Pass2Output,
        client=client,
        settings=settings,
    )


def run_pass3(
    report: MealReport,
    thresholds: GateThresholds | None = None,
    *,
    settings: Settings | None = None,
    client: Any | None = None,
) -> GateOutput:
    settings = settings or get_settings()
    return run_pass(
        model=settings.model_for("pass3"),
        system=prompts.PASS3_SYSTEM,
        user=prompts.pass3_user(report, thresholds or GateThresholds()),
        schema=GateOutput,
        client=client,
        settings=settings,
    )

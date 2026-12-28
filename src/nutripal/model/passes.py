"""One function per pass: picks the per-pass model from ``Settings`` and runs it.

    run_pass1(images)                 -> Pass1Output   (blind vision; photos only)
    run_pass2(estimate_json, notes)   -> Pass2Output   (reconcile; no photos re-sent)
    run_pass3(gate, report)           -> GateOutput    (words the questions the gate chose)

Each pass's model is independently configurable via ``PASS1_MODEL`` / ``PASS2_MODEL`` /
``PASS3_MODEL`` (falling back to ``DEFAULT_MODEL``), and so is its effort (``PASS1_EFFORT``, ...,
falling back to ``DEFAULT_EFFORT``). The deterministic layer runs *between*
these calls - see :mod:`nutripal.nutrition` - and so does the gate's ask-or-report decision
(:func:`nutripal.gate.evaluate_gate`), which decides whether Pass 3 runs at all.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from nutripal.config import Settings, get_settings
from nutripal.gate import apply_phrasing
from nutripal.schemas import (
    Exchange,
    GateOutput,
    MealReport,
    Pass1Output,
    Pass2Output,
    Pass3Output,
)

from . import prompts
from .runner import build_request, image_block, run_pass, run_request

PHOTO_LABEL = "Photo {n}:"  # the text block before each photo; Pass 1's prompt refers to it


def photo_blocks(images: list[Any]) -> list[dict[str, Any]]:
    """Each photo as an image block after a "Photo n:" label, so Pass 1 can say which photo
    showed what. A single photo is labeled too, so one prompt fits any number of photos.
    Entries may be ready image blocks, file paths, or raw bytes."""
    blocks: list[dict[str, Any]] = []
    for n, image in enumerate(images, start=1):
        blocks.append({"type": "text", "text": PHOTO_LABEL.format(n=n)})
        blocks.append(image if isinstance(image, dict) else image_block(image))
    return blocks


def pass1_request(
    images: list[Any],
    *,
    user: str | None = None,
    settings: Settings | None = None,
    cache_system: bool = False,
) -> dict[str, Any]:
    """Pass 1's exact request, unsent: what :func:`run_pass1` sends and a benchmark batch
    submits. ``cache_system`` marks the system prompt for prompt caching."""
    settings = settings or get_settings()
    return build_request(
        model=settings.model_for("pass1"),
        system=prompts.PASS1_SYSTEM,
        user=user or prompts.PASS1_USER,
        schema=Pass1Output,
        max_tokens=settings.max_tokens,
        images=photo_blocks(images),
        effort=settings.effort_for("pass1"),
        cache_system=cache_system,
    )


def run_pass1(
    images: list[Any],
    *,
    user: str | None = None,
    settings: Settings | None = None,
    client: Any | None = None,
) -> Pass1Output:
    settings = settings or get_settings()
    request = pass1_request(images, user=user, settings=settings)
    return run_request(request, Pass1Output, client=client, settings=settings)


def run_pass2(
    visual_estimate_json: str,
    user_notes: str,
    *,
    exchanges: Sequence[Exchange] = (),
    settings: Settings | None = None,
    client: Any | None = None,
) -> Pass2Output:
    """Reconcile the (enriched) visual estimate with the notes and any clarification replies."""
    settings = settings or get_settings()
    return run_pass(
        model=settings.model_for("pass2"),
        system=prompts.PASS2_SYSTEM,
        user=prompts.pass2_user(visual_estimate_json, user_notes, exchanges),
        schema=Pass2Output,
        client=client,
        settings=settings,
        effort=settings.effort_for("pass2"),
    )


def run_pass3(
    gate: GateOutput,
    report: MealReport,
    *,
    settings: Settings | None = None,
    client: Any | None = None,
) -> GateOutput:
    """Word the questions ``evaluate_gate`` chose, for voice; returns ``gate`` with that wording.

    The model sees only the chosen questions and changes only their text: the decision, the
    question types, their order and every number stay the code's. With nothing to ask, returns
    ``gate`` unchanged without calling the model.
    """
    if not gate.clarifications:
        return gate
    settings = settings or get_settings()
    phrased = run_pass(
        model=settings.model_for("pass3"),
        system=prompts.PASS3_SYSTEM,
        user=prompts.pass3_user(gate, report),
        schema=Pass3Output,
        client=client,
        settings=settings,
        effort=settings.effort_for("pass3"),
    )
    return apply_phrasing(gate, phrased)

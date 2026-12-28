"""End-to-end photo->macro flow: the three model passes with the deterministic layer between.

    Photos --Pass 1--> visual estimate
                         |
              [code] enrich_estimate: each item's database match
                         |
              (notes, replies) --Pass 2--> reconciled items
                         |
              [code] build_meal_report --> MealReport
                         |
              [code] evaluate_gate --> nothing to ask? -> done (no Pass 3 call)
                         |
                       Pass 3 words the chosen questions --> ask, keep each reply with its
                         +------------------------------------- questions, back into Pass 2

Pass 1 runs once - the photo estimate is fixed and must never be re-opened by the user's
words (that is the whole point of the blind-first design). Clarification replies re-enter at
Pass 2 only, each paired with the questions it answers: "about two" means nothing without "How
many eggs were there?". The gate's ask-or-report decision is pure code; the model is called
only to word the questions, so a meal that passes costs two model calls. A question is never
asked twice in one meal. Supply ``answer_fn`` to drive the loop (e.g. the voice layer); without
it the call returns after one round with whatever the gate decided.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel

from nutripal.config import Settings, get_settings
from nutripal.gate import evaluate_gate
from nutripal.model import run_pass1, run_pass2, run_pass3
from nutripal.nutrition import build_meal_report, default_db_and_cache, enrich_estimate
from nutripal.nutrition.types import Cache, NutritionDB
from nutripal.schemas import (
    AskedQuestion,
    Clarification,
    Exchange,
    GateOutput,
    GateThresholds,
    MealReport,
    Pass1Output,
    Pass2Output,
)

# Given a round's questions, returns one reply for all of them (a spoken answer), or one reply
# per question in order (None or "" for a question left unanswered). None ends the loop.
Reply = str | Sequence[str | None] | None
AnswerFn = Callable[[list[Clarification]], Reply]


class MealAnalysis(BaseModel):
    """The full result: every pass's output plus the final report and how many rounds it took."""

    pass1: Pass1Output
    pass2: Pass2Output
    report: MealReport
    gate: GateOutput
    notes: str
    exchanges: list[Exchange]
    rounds: int


def exchanges_for(clarifications: list[Clarification], reply: Reply) -> list[Exchange]:
    """Pair what the user said with the questions it answers. Empty if they said nothing."""
    asked = [AskedQuestion(item_id=c.item_id, type=c.type, question=c.question)
             for c in clarifications]
    if reply is None or isinstance(reply, str):
        text = (reply or "").strip()
        return [Exchange(asked=asked, reply=text)] if text else []
    if len(reply) != len(asked):
        raise ValueError(f"{len(reply)} replies for {len(asked)} questions")
    return [Exchange(asked=[question], reply=text.strip())
            for question, text in zip(asked, reply, strict=True) if text and text.strip()]


def analyze_meal(
    images: list[Any],
    notes: str = "",
    *,
    db: NutritionDB | None = None,
    cache: Cache | None = None,
    thresholds: GateThresholds | None = None,
    answer_fn: AnswerFn | None = None,
    max_rounds: int = 2,
    settings: Settings | None = None,
    client: Any | None = None,
) -> MealAnalysis:
    """Run the whole subagent over one meal's photos (+ optional notes).

    ``db``/``cache`` default to the USDA client from settings (needs ``USDA_FDC_API_KEY``);
    ``client`` defaults to an Anthropic client per pass (needs ``ANTHROPIC_API_KEY``). Both are
    injectable for testing. ``thresholds`` tune the gate (:class:`GateThresholds`). Returns a
    :class:`MealAnalysis`; inspect ``gate.finalize`` and ``gate.clarifications`` for whether
    questions remain.
    """
    settings = settings or get_settings()
    thresholds = thresholds or GateThresholds()
    if db is None:
        db, cache = default_db_and_cache()

    # Pass 1: blind vision, once. The estimate is the anchor from here on.
    pass1 = run_pass1(images, settings=settings, client=client)
    # Touchpoint 1: Pass 2 sees what each item matched in the database.
    estimate_json = json.dumps(enrich_estimate(pass1, db=db, cache=cache), indent=2)

    exchanges: list[Exchange] = []
    asked: set[tuple[str, str]] = set()  # (item_id, type) pairs already put to the user
    rounds = 0
    while True:
        pass2 = run_pass2(
            estimate_json, notes, exchanges=exchanges, settings=settings, client=client
        )
        report = build_meal_report(
            pass2, db=db, cache=cache, swing_mode=settings.swing_aggregation
        )
        gate = evaluate_gate(report, thresholds, asked=asked)  # code: ask or report

        if gate.finalize or (answer_fn is not None and rounds >= max_rounds):
            break  # nothing to ask, or out of rounds (leftover questions keep the plain wording)
        gate = run_pass3(gate, report, settings=settings, client=client)  # word the questions
        if answer_fn is None:
            break  # the caller asks them

        replied = exchanges_for(gate.clarifications, answer_fn(gate.clarifications))
        if not replied:
            break
        asked.update((c.item_id, c.type) for c in gate.clarifications)
        exchanges.extend(replied)
        rounds += 1

    return MealAnalysis(
        pass1=pass1,
        pass2=pass2,
        report=report,
        gate=gate,
        notes=notes,
        exchanges=exchanges,
        rounds=rounds,
    )

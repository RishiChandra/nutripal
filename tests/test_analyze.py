"""Tests for the end-to-end orchestrator in nutripal.analyze.

A ``FakeClient`` returns each model call's JSON in sequence; a ``FakeDB`` resolves foods offline.
The gate is code, so whether a round asks depends on the portions in the Pass 2 JSON: a tight
one passes with no Pass 3 call, a wide one is asked about and Pass 3 only words the question.
No network.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from nutripal import analyze_meal
from nutripal.analyze import MealAnalysis, exchanges_for
from nutripal.config import Settings
from nutripal.model import prompts
from nutripal.nutrition import FoodHit
from nutripal.schemas import AskedQuestion, Clarification, Exchange, GateThresholds

PASS1_JSON = (
    '{"items":[{"id":"item_1","name":"chicken","state":"grilled",'
    '"db_query":"chicken","portion":{"grams":140,"grams_low":110,'
    '"grams_high":185},"recognition_confidence":0.9,"portion_confidence":0.5}],'
    '"scene":{"photo_count":1,"single_angle":true}}'
)


def _pass2_item(id: str, name: str, grams: int, low: int, high: int) -> str:
    return (
        f'{{"id":"{id}","name":"{name}","db_query":"{name}",'
        f'"portion":{{"grams":{grams},"grams_low":{low},"grams_high":{high}}},'
        '"recognition_confidence":0.95,"portion_confidence":0.85,"overall_confidence":0.88,'
        '"reconciliation":{"signal":"agrees","action":"ok"}}'
    )


def _pass2(*items: str) -> str:
    return f'{{"items":[{",".join(items)}],"meal_confidence":0.82}}'


PASS2_TIGHT = _pass2(_pass2_item("item_1", "chicken", 170, 160, 180))  # swing 33 kcal: passes
PASS2_WIDE = _pass2(_pass2_item("item_1", "chicken", 170, 110, 250))  # swing 231 kcal: asks
PASS2_TWO_WIDE = _pass2(
    _pass2_item("item_1", "chicken", 170, 110, 250),  # swing 231
    _pass2_item("item_2", "rice", 200, 120, 300),  # swing 234
)
PHRASED = '{"questions":[{"item_id":"item_1","question":"One chicken breast, or two?"}]}'

CHICKEN = FoodHit(
    fdc_id=1,
    description="Chicken, breast, grilled",
    per_100g={"kcal": 165, "protein": 31, "fat": 3.6, "carb": 0, "fiber": 0},
    score=0.9,
)
RICE = FoodHit(fdc_id=2, description="Rice, white, cooked", per_100g={"kcal": 130}, score=0.95)


class _Block:
    def __init__(self, text: str):
        self.type = "text"
        self.text = text


class _Messages:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[_Block(self._responses.pop(0))])


class FakeClient:
    def __init__(self, *responses):
        self.messages = _Messages(responses)
        self.beta = SimpleNamespace(messages=self.messages)  # fallback-enabled models use beta


class FakeDB:
    def search(self, query: str, *, prep: str | None = None, brand: str | None = None):
        return {"chicken": CHICKEN, "rice": RICE}.get(query.lower())


def _last_user_text(call: dict) -> str:
    return call["messages"][0]["content"][-1]["text"]


def test_passing_meal_makes_no_pass3_call():
    client = FakeClient(PASS1_JSON, PASS2_TIGHT)
    result = analyze_meal(
        [b"img"], "grilled chicken", db=FakeDB(), client=client, settings=Settings()
    )

    assert isinstance(result, MealAnalysis)
    assert result.gate.gate == "pass"
    assert result.gate.finalize is True
    assert result.rounds == 0
    assert result.report.total_kcal_point == 280.5  # 170g * 1.65 kcal/g from FakeDB
    assert len(client.messages.calls) == 2  # pass1, pass2; the gate decided in code


def test_clarification_loop_feeds_answer_into_pass2():
    client = FakeClient(PASS1_JSON, PASS2_WIDE, PHRASED, PASS2_TIGHT)
    answers = []

    def answer_fn(clarifications):
        answers.append(clarifications)
        return "about one breast"

    result = analyze_meal(
        [b"img"], "", db=FakeDB(), client=client, answer_fn=answer_fn, settings=Settings()
    )

    assert result.rounds == 1
    assert result.gate.gate == "pass" and result.gate.finalize is True
    assert result.notes == ""  # the user's own notes, untouched
    assert len(answers) == 1  # asked once, in the model's words
    assert answers[0][0].question == "One chicken breast, or two?"
    assert answers[0][0].type == "portion"
    asked = AskedQuestion(item_id="item_1", type="portion", question="One chicken breast, or two?")
    assert result.exchanges == [Exchange(asked=[asked], reply="about one breast")]
    # 4 model calls: p1, p2 (wide), p3 (words the question), p2 again (tight: passes, no p3)
    assert len(client.messages.calls) == 4
    assert client.messages.calls[2]["system"] == prompts.PASS3_SYSTEM
    # the reply re-entered at the SECOND Pass 2 (call index 3), not Pass 1, with its question
    first, second = (_last_user_text(client.messages.calls[i]) for i in (1, 3))
    assert "CLARIFICATIONS" not in first
    assert "VISUAL_ESTIMATE" in second
    replies = json.loads(second.split("CLARIFICATIONS:\n", 1)[1].rsplit("\n\nReconcile", 1)[0])
    assert replies == [{"asked": [asked.model_dump()], "reply": "about one breast"}]


def test_never_asks_the_same_question_twice():
    # The answer didn't narrow the chicken: the gate still wants it, but it was already asked.
    client = FakeClient(PASS1_JSON, PASS2_WIDE, PHRASED, PASS2_WIDE)
    answers = []
    result = analyze_meal(
        [b"img"],
        "",
        db=FakeDB(),
        client=client,
        answer_fn=lambda c: answers.append(c) or "not sure",
        settings=Settings(),
    )
    assert len(answers) == 1
    assert result.rounds == 1
    assert result.gate.gate == "needs_clarification"
    assert result.gate.finalize is True  # nothing left to ask
    assert result.gate.clarifications == []
    assert len(client.messages.calls) == 4  # no second Pass 3


def test_stops_at_max_rounds_when_gate_keeps_asking():
    client = FakeClient(PASS1_JSON, PASS2_TWO_WIDE, PHRASED, PASS2_TWO_WIDE)
    result = analyze_meal(
        [b"img"],
        "",
        db=FakeDB(),
        thresholds=GateThresholds(max_questions=1),
        client=client,
        answer_fn=lambda c: "x",
        max_rounds=1,
        settings=Settings(),
    )
    assert result.rounds == 1
    assert result.gate.finalize is False  # still unresolved, but capped
    # round 1 asked about the rice (bigger swing); the chicken is next in line, never worded
    assert [(c.item_id, c.type) for c in result.gate.clarifications] == [("item_1", "portion")]
    assert result.gate.clarifications[0].question == "Roughly how much chicken was there?"
    assert len(client.messages.calls) == 4  # p1, p2, p3, p2


def test_no_answer_fn_returns_worded_questions_after_first_gate():
    client = FakeClient(PASS1_JSON, PASS2_WIDE, PHRASED)
    result = analyze_meal([b"img"], "", db=FakeDB(), client=client, settings=Settings())
    assert result.rounds == 0
    assert result.gate.finalize is False
    # questions surfaced for the caller to handle, already worded for voice
    assert [c.question for c in result.gate.clarifications] == ["One chicken breast, or two?"]
    assert len(client.messages.calls) == 3


def test_pass2_sees_each_items_database_match():
    client = FakeClient(PASS1_JSON, PASS2_TIGHT)
    analyze_meal([b"img"], "", db=FakeDB(), client=client, settings=Settings())
    estimate = _last_user_text(client.messages.calls[1]).split("VISUAL_ESTIMATE:\n", 1)[1]
    estimate = json.loads(estimate.split("\n\nUSER_NOTES", 1)[0])
    assert estimate["items"][0]["db_match"] == {
        "description": "Chicken, breast, grilled",
        "match_confidence": 0.9,
        "kcal_per_100g": 165,
    }


def _clarifications(*item_ids: str) -> list[Clarification]:
    return [
        Clarification(item_id=i, type="portion", question=f"How much {i}?", removes_kcal_swing=50)
        for i in item_ids
    ]


def test_one_spoken_reply_answers_every_question_of_its_round():
    (exchange,) = exchanges_for(_clarifications("item_1", "item_2"), " two eggs, butter ")
    assert [q.item_id for q in exchange.asked] == ["item_1", "item_2"]
    assert exchange.reply == "two eggs, butter"


def test_replies_per_question_skip_the_unanswered_ones():
    exchanges = exchanges_for(_clarifications("item_1", "item_2", "item_3"), ["two", None, " "])
    assert [(e.asked[0].item_id, e.reply) for e in exchanges] == [("item_1", "two")]
    assert exchanges_for(_clarifications("item_1"), "") == []
    assert exchanges_for(_clarifications("item_1"), None) == []
    with pytest.raises(ValueError):
        exchanges_for(_clarifications("item_1", "item_2"), ["two"])

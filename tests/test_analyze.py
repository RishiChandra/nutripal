"""Tests for the end-to-end orchestrator in nutripal.analyze.

A ``FakeClient`` returns each pass's JSON in sequence (Pass1, Pass2, Pass3, then Pass2, Pass3
again on a clarification round); a ``FakeDB`` resolves foods offline. No network.
"""
from __future__ import annotations

from types import SimpleNamespace

from nutripal import analyze_meal
from nutripal.analyze import MealAnalysis
from nutripal.config import Settings
from nutripal.nutrition import FoodHit

PASS1_JSON = (
    '{"items":[{"id":"item_1","name":"chicken","state":"grilled",'
    '"db_query":"chicken breast grilled","portion":{"grams":140,"grams_low":110,'
    '"grams_high":185},"recognition_confidence":0.9,"portion_confidence":0.5}],'
    '"scene":{"photo_count":1,"single_angle":true}}'
)
PASS2_JSON = (
    '{"items":[{"id":"item_1","name":"chicken","db_query":"chicken breast grilled",'
    '"portion":{"grams":170,"grams_low":150,"grams_high":190},'
    '"recognition_confidence":0.95,"portion_confidence":0.85,"overall_confidence":0.88,'
    '"reconciliation":{"signal":"agrees","action":"ok"}}],"meal_confidence":0.82}'
)
GATE_PASS = '{"gate":"pass","total_kcal_point":280,"total_kcal_swing":66,"finalize":true}'
GATE_NEEDS = (
    '{"gate":"needs_clarification","total_kcal_point":640,"total_kcal_swing":185,'
    '"finalize":false,"clarifications":[{"item_id":"item_1","type":"portion",'
    '"question":"Rice about a cup, or two?","removes_kcal_swing":95}]}'
)

CHICKEN = FoodHit(
    fdc_id=1,
    description="Chicken, breast, grilled",
    per_100g={"kcal": 165, "protein": 31, "fat": 3.6, "carb": 0, "fiber": 0},
    score=0.9,
)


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
    def search(self, query: str, *, prep: str | None = None):
        return CHICKEN if "chicken" in query.lower() else None


def _last_user_text(call: dict) -> str:
    return call["messages"][0]["content"][-1]["text"]


def test_finalizes_in_one_round():
    client = FakeClient(PASS1_JSON, PASS2_JSON, GATE_PASS)
    result = analyze_meal(
        [b"img"], "grilled chicken", db=FakeDB(), client=client, settings=Settings()
    )

    assert isinstance(result, MealAnalysis)
    assert result.gate.finalize is True
    assert result.rounds == 0
    assert result.report.total_kcal_point == 280.5  # 170g * 1.65 kcal/g from FakeDB
    assert len(client.messages.calls) == 3  # pass1, pass2, pass3


def test_clarification_loop_feeds_answer_into_pass2():
    client = FakeClient(PASS1_JSON, PASS2_JSON, GATE_NEEDS, PASS2_JSON, GATE_PASS)
    answers = []

    def answer_fn(clarifications):
        answers.append(clarifications)
        return "about one cup"

    result = analyze_meal(
        [b"img"], "", db=FakeDB(), client=client, answer_fn=answer_fn, settings=Settings()
    )

    assert result.rounds == 1
    assert result.gate.finalize is True
    assert "about one cup" in result.notes
    assert len(answers) == 1  # asked once
    # 5 model calls: p1, p2, p3(needs), p2(again), p3(pass)
    assert len(client.messages.calls) == 5
    # the answer re-entered at the SECOND Pass 2 (call index 3), not Pass 1
    assert "about one cup" in _last_user_text(client.messages.calls[3])
    assert "VISUAL_ESTIMATE" in _last_user_text(client.messages.calls[3])


def test_stops_at_max_rounds_when_gate_keeps_asking():
    client = FakeClient(PASS1_JSON, PASS2_JSON, GATE_NEEDS, PASS2_JSON, GATE_NEEDS)
    result = analyze_meal(
        [b"img"],
        "",
        db=FakeDB(),
        client=client,
        answer_fn=lambda c: "x",
        max_rounds=1,
        settings=Settings(),
    )
    assert result.rounds == 1
    assert result.gate.finalize is False  # still unresolved, but capped
    assert len(client.messages.calls) == 5


def test_no_answer_fn_returns_after_first_gate():
    client = FakeClient(PASS1_JSON, PASS2_JSON, GATE_NEEDS)
    result = analyze_meal([b"img"], "", db=FakeDB(), client=client, settings=Settings())
    assert result.rounds == 0
    assert result.gate.finalize is False
    assert result.gate.clarifications  # questions surfaced for the caller to handle
    assert len(client.messages.calls) == 3

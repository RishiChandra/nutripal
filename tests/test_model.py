"""Tests for the Phase 2 model layer.

A ``FakeClient`` stands in for ``anthropic.Anthropic`` and records every ``messages.create``
call, so we verify model selection, image attachment, prompt assembly, and JSON parsing
without any network.
"""
from __future__ import annotations

import base64
from types import SimpleNamespace

from nutripal.config import Settings
from nutripal.model import image_block, prompts, run_pass1, run_pass2, run_pass3
from nutripal.schemas import GateOutput, MealReport, Pass1Output, Pass2Output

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
GATE_JSON = '{"gate":"pass","total_kcal_point":0,"total_kcal_swing":0,"finalize":true}'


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


# --- config -----------------------------------------------------------------


def test_model_for_override_then_default():
    s = Settings(default_model="d", pass2_model="p2")
    assert s.model_for("pass1") == "d"
    assert s.model_for("pass2") == "p2"
    assert s.model_for("pass3") == "d"


# --- pass 1 -----------------------------------------------------------------


def test_run_pass1_attaches_image_and_selects_model(tmp_path):
    img = tmp_path / "meal.png"
    img.write_bytes(b"\x89PNG-fake-bytes")
    client = FakeClient(PASS1_JSON)

    out = run_pass1([str(img)], client=client, settings=Settings(default_model="claude-opus-5"))

    assert isinstance(out, Pass1Output)
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-5"          # pass1 falls back to default_model
    assert call["max_tokens"] == 16000
    assert call["system"] == prompts.PASS1_SYSTEM
    content = call["messages"][0]["content"]
    assert content[0]["type"] == "image"             # image first
    assert content[0]["source"]["media_type"] == "image/png"
    assert content[-1]["type"] == "text"             # text last


def test_run_pass1_no_images_and_strips_code_fence():
    client = FakeClient("```json\n" + PASS1_JSON + "\n```")
    out = run_pass1([], client=client, settings=Settings())
    assert isinstance(out, Pass1Output)
    content = client.messages.calls[0]["messages"][0]["content"]
    assert all(b["type"] == "text" for b in content)  # no image blocks


# --- pass 2 -----------------------------------------------------------------


def test_run_pass2_uses_override_model_no_images_and_embeds_notes():
    client = FakeClient(PASS2_JSON)
    settings = Settings(default_model="claude-sonnet-5", pass2_model="claude-opus-5")

    out = run_pass2("{\"items\":[]}", "about 6oz chicken", client=client, settings=settings)

    assert isinstance(out, Pass2Output)
    call = client.messages.calls[0]
    assert call["model"] == "claude-opus-5"
    content = call["messages"][0]["content"]
    assert all(b["type"] == "text" for b in content)  # photos are not re-sent in Pass 2
    user_text = content[-1]["text"]
    assert "VISUAL_ESTIMATE" in user_text
    assert "about 6oz chicken" in user_text


# --- pass 3 -----------------------------------------------------------------


def test_run_pass3_builds_thresholds_and_report():
    client = FakeClient(GATE_JSON)
    report = MealReport(
        items=[],
        totals={"kcal": 0.0},
        total_kcal_point=0.0,
        total_kcal_swing=0.0,
        kcal_band=(0.0, 0.0),
    )
    out = run_pass3(report, client=client, settings=Settings(pass3_model="claude-haiku-4-5"))

    assert isinstance(out, GateOutput)
    assert out.finalize is True
    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-4-5"
    user_text = call["messages"][0]["content"][-1]["text"]
    assert "THRESHOLDS" in user_text and "REPORT" in user_text


# --- helpers ----------------------------------------------------------------


def test_image_block_from_bytes_roundtrips():
    blk = image_block(b"\x89PNG-bytes", media_type="image/png")
    assert blk["type"] == "image"
    assert blk["source"]["media_type"] == "image/png"
    assert base64.standard_b64decode(blk["source"]["data"]) == b"\x89PNG-bytes"

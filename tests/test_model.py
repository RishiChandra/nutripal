"""Tests for the Phase 2 model layer.

A ``FakeClient`` stands in for ``anthropic.Anthropic`` and records every ``messages.create``
call, so we verify model selection, image attachment, prompt assembly, and JSON parsing
without any network.
"""
from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from nutripal.config import Settings
from nutripal.gate import evaluate_gate
from nutripal.model import (
    image_block,
    pass1_request,
    prompts,
    run_pass1,
    run_pass2,
    run_pass3,
)
from nutripal.model.runner import FALLBACK_BETA, PassError
from nutripal.nutrition import ResolvedFood, aggregate, scale_item
from nutripal.schemas import DbMatch, MealReport, Pass1Output, Pass2Output, Portion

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
PHRASED_JSON = '{"questions":[{"item_id":"item_1","question":"One chicken breast, or two?"}]}'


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
        reply = self._responses.pop(0)
        if isinstance(reply, str):
            return SimpleNamespace(content=[_Block(reply)], stop_reason="end_turn")
        return reply  # a ready-made response, e.g. a refusal


class FakeClient:
    def __init__(self, *responses):
        self.messages = _Messages(responses)
        self.beta = SimpleNamespace(messages=self.messages)  # one recorder for both endpoints


# --- config -----------------------------------------------------------------


def test_model_for_override_then_default():
    s = Settings(default_model="d", pass2_model="p2")
    assert s.model_for("pass1") == "d"
    assert s.model_for("pass2") == "p2"
    assert s.model_for("pass3") == "d"


def test_effort_for_override_then_default_and_none_leaves_it_out():
    s = Settings(_env_file=None, pass1_effort="high", pass3_effort="none")
    assert (s.effort_for("pass1"), s.effort_for("pass2"), s.effort_for("pass3")) == (
        "high",
        "medium",
        None,
    )
    assert Settings(_env_file=None, default_effort="none").effort_for("pass2") is None


def test_no_effort_means_no_effort_parameter():
    client = FakeClient(PASS2_JSON)
    run_pass2("{}", "", client=client, settings=_settings(default_effort="none"))
    assert "effort" not in client.messages.calls[0]["output_config"]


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
    assert call["output_config"]["effort"] == "medium"  # sent explicitly, never left to the model
    content = call["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "Photo 1:"}  # every photo is labeled
    assert content[1]["type"] == "image"
    assert content[1]["source"]["media_type"] == "image/png"
    assert content[-1]["type"] == "text"             # text last


def test_run_pass1_labels_each_photo_in_order():
    client = FakeClient(PASS1_JSON)
    run_pass1([b"top", b"side"], client=client, settings=Settings())
    content = client.messages.calls[0]["messages"][0]["content"]
    assert [b["type"] for b in content] == ["text", "image", "text", "image", "text"]
    assert [content[0]["text"], content[2]["text"]] == ["Photo 1:", "Photo 2:"]


def test_pass1_request_is_what_run_pass1_sends():
    client = FakeClient(PASS1_JSON)
    settings = Settings()
    run_pass1([b"top"], client=client, settings=settings)
    sent = {k: v for k, v in client.messages.calls[0].items() if k not in ("betas", "fallbacks")}
    assert sent == pass1_request([b"top"], settings=settings)


def test_cache_system_marks_the_system_prompt_as_a_cache_prefix():
    request = pass1_request([b"top"], settings=Settings(), cache_system=True)
    assert request["system"] == [
        {"type": "text", "text": prompts.PASS1_SYSTEM, "cache_control": {"type": "ephemeral"}}
    ]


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


def _wide_chicken():
    """A one-item meal the code gate asks about: 110-250 g at 1.65 kcal/g swings 231 kcal."""
    item = scale_item(
        id="item_1",
        name="chicken breast",
        portion=Portion(grams=170, grams_low=110, grams_high=250, description="one breast"),
        resolved=ResolvedFood(
            db_match=DbMatch(fdc_id=1, description="Chicken, breast", match_confidence=0.97),
            per_g={"kcal": 1.65},
        ),
        recognition_confidence=0.95,
    )
    report = aggregate([item], swing_mode="linear")
    return evaluate_gate(report), report


def test_run_pass3_words_only_the_chosen_questions():
    gate, report = _wide_chicken()
    client = FakeClient(PHRASED_JSON)

    out = run_pass3(gate, report, client=client, settings=Settings(pass3_model="claude-haiku-4-5"))

    call = client.messages.calls[0]
    assert call["model"] == "claude-haiku-4-5"
    assert call["system"] == prompts.PASS3_SYSTEM
    user_text = call["messages"][0]["content"][-1]["text"]
    assert '"item_id": "item_1"' in user_text and '"type": "portion"' in user_text
    assert '"grams_low": 110.0' in user_text and '"portion_description": "one breast"' in user_text
    assert "kcal" not in user_text  # the model words the question; the math stays in code
    assert out.clarifications[0].question == "One chicken breast, or two?"
    # nothing but the wording changed
    assert out.clarifications[0].removes_kcal_swing == gate.clarifications[0].removes_kcal_swing
    assert out.model_dump(exclude={"clarifications"}) == gate.model_dump(
        exclude={"clarifications"}
    )


def test_run_pass3_identity_question_carries_the_gates_reason():
    item = scale_item(
        id="item_1",
        name="cheese bagel",
        portion=Portion(grams=110, grams_low=105, grams_high=115),
        resolved=ResolvedFood(
            db_match=DbMatch(
                fdc_id=2, description="Pretzels, soft, topped with cheese", match_confidence=0.44
            ),
            per_g={"kcal": 3.4},
        ),
        recognition_confidence=0.9,
    )
    report = aggregate([item], swing_mode="linear")
    client = FakeClient('{"questions":[]}')
    out = run_pass3(evaluate_gate(report), report, client=client, settings=Settings())
    user_text = client.messages.calls[0]["messages"][0]["content"][-1]["text"]
    assert '"type": "identity"' in user_text
    assert "Pretzels, soft, topped with cheese" in user_text  # the alternative worth naming
    assert out.clarifications[0].question == "What exactly was the cheese bagel?"  # fallback


def test_run_pass3_skips_the_model_when_nothing_to_ask():
    report = MealReport(
        items=[],
        totals={"kcal": 0.0},
        total_kcal_point=0.0,
        total_kcal_swing=0.0,
        kcal_band=(0.0, 0.0),
    )
    gate = evaluate_gate(report)
    client = FakeClient()  # any call would fail: no responses queued
    assert run_pass3(gate, report, client=client, settings=Settings()) is gate
    assert client.messages.calls == []


# --- helpers ----------------------------------------------------------------


def test_image_block_from_bytes_roundtrips():
    blk = image_block(b"\x89PNG-bytes", media_type="image/png")
    assert blk["type"] == "image"
    assert blk["source"]["media_type"] == "image/png"
    assert base64.standard_b64decode(blk["source"]["data"]) == b"\x89PNG-bytes"


def test_image_block_rejects_heic_with_a_hint(tmp_path):
    photo = tmp_path / "IMG_0001.HEIC"
    photo.write_bytes(b"not-really-heic")
    with pytest.raises(ValueError, match="sips"):
        image_block(photo)


# --- refusal fallback and stop reasons -----------------------------------------


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)  # ignore the developer's local .env


def test_supported_model_opts_into_server_side_fallback():
    client = FakeClient(PASS2_JSON)
    run_pass2("{}", "", client=client, settings=_settings(default_model="claude-opus-5-5"))
    call = client.messages.calls[0]
    assert call["betas"] == [FALLBACK_BETA]
    assert call["fallbacks"] == "default"


def test_fallback_skipped_for_other_models_or_when_disabled():
    for settings in (
        _settings(default_model="claude-haiku-5-5"),
        _settings(default_model="claude-opus-5-5", refusal_fallback=False),
    ):
        client = FakeClient(PASS2_JSON)
        run_pass2("{}", "", client=client, settings=settings)
        assert "betas" not in client.messages.calls[0]
        assert "fallbacks" not in client.messages.calls[0]


def test_refusal_raises_pass_error_with_category():
    refused = SimpleNamespace(
        content=[], stop_reason="refusal", stop_details=SimpleNamespace(category="bio")
    )
    with pytest.raises(PassError, match="declined.*bio"):
        run_pass2("{}", "", client=FakeClient(refused), settings=_settings())


def test_every_pass_requests_structured_output_for_its_schema():
    gate, report = _wide_chicken()
    client = FakeClient(PASS1_JSON, PASS2_JSON, PHRASED_JSON)
    run_pass1([], client=client, settings=_settings())
    run_pass2("{}", "", client=client, settings=_settings())
    run_pass3(gate, report, client=client, settings=_settings())
    expected = ({"items", "scene"}, {"meal_confidence"}, {"questions"})
    for call, fields in zip(client.messages.calls, expected, strict=True):
        fmt = call["output_config"]["format"]
        assert fmt["type"] == "json_schema"
        assert fields <= set(fmt["schema"]["properties"])


def test_truncated_output_raises_pass_error():
    truncated = SimpleNamespace(content=[_Block('{"items": [')], stop_reason="max_tokens")
    with pytest.raises(PassError, match="MAX_TOKENS"):
        run_pass2("{}", "", client=FakeClient(truncated), settings=_settings())

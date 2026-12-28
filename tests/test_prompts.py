"""The prompts' own examples must obey the rules the prompts state, and the design doc's copy of
each revised prompt must match the runtime copy in ``nutripal.model.prompts``."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from nutripal.model import prompts
from nutripal.model.runner import json_format
from nutripal.schemas import AskedQuestion, Exchange, Pass1Output, Pass2Output

DOC = Path(__file__).resolve().parents[1] / "docs" / "photo_subagent_prompts.md"


def _example(system: str) -> dict:
    """The JSON example a system prompt ends with, between "Output schema" and "Return ONLY"."""
    body = system.split("Output schema", 1)[1]
    body = body[body.index("{") : body.rindex("Return ONLY")]
    return json.loads(body[: body.rindex("}") + 1])


def _doc_section(title: str) -> str:
    text = DOC.read_text()
    start = text.index(f"## {title}")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else None]


def _code_block(section: str, heading: str) -> str:
    after = section.split(f"### {heading}", 1)[1]
    match = re.search(r"```[a-z]*\n(.*?)\n```", after, re.S)
    assert match, f"no code block under {heading}"
    return match.group(1)


def test_pass1_example_is_valid_output():
    example = Pass1Output.model_validate(_example(prompts.PASS1_SYSTEM))
    assert [item.id for item in example.items] == ["item_1", "item_2", "item_3"]
    assert example.items[0].brand == "Coca-Cola"
    assert all(item.brand is None for item in example.items[1:])


# The prompt's portion-confidence scale: how far off the grams may be at each anchor.
SCALE = {0.9: 0.10, 0.7: 0.30, 0.5: 0.55, 0.3: 1.05}


def test_pass1_example_ranges_follow_the_confidence_scale():
    example = Pass1Output.model_validate(_example(prompts.PASS1_SYSTEM))
    confidences = set()
    for item in example.items:
        p = item.portion
        spread = max(1 - p.grams_low / p.grams, p.grams_high / p.grams - 1)
        assert spread <= SCALE[item.portion_confidence], item.name
        confidences.add(item.portion_confidence)
    assert len(confidences) == len(example.items)  # contrasting items, not one default


def test_pass1_example_queries_name_the_main_food_first():
    example = Pass1Output.model_validate(_example(prompts.PASS1_SYSTEM))
    for item in example.items:
        assert "," in item.db_query
        if item.brand:
            assert item.brand.lower() not in item.db_query.lower()


def test_pass1_prompt_assumes_no_plate_size():
    assert "26-28 cm diameter" not in prompts.PASS1_SYSTEM
    assert "plate ~27cm" not in prompts.PASS1_SYSTEM


def test_brand_is_in_the_structured_output_schema():
    item = json_format(Pass1Output)["schema"]["$defs"]["Pass1Item"]
    assert "brand" in item["properties"]


@pytest.mark.parametrize(
    ("pass_name", "title"),
    [
        ("PASS1", "Pass 1 — Blind Vision Extraction"),
        ("PASS2", "Pass 2 — Reconcile With User Notes"),
    ],
)
def test_design_doc_matches_the_runtime_prompt(pass_name, title):
    system = getattr(prompts, f"{pass_name}_SYSTEM")
    section = _doc_section(title)
    doc_system = _code_block(section, "System")
    runtime_body = system.split("\n\nOutput schema", 1)[0]
    assert doc_system.split("\n\nReturn ONLY", 1)[0] == runtime_body
    assert json.loads(_code_block(section, "Output schema")) == _example(system)


def test_pass2_example_is_valid_output():
    example = Pass2Output.model_validate(_example(prompts.PASS2_SYSTEM))
    assert example.items[0].db_query == "chicken breast, grilled, skinless"  # USDA order
    assert "db_match" not in json.dumps(_example(prompts.PASS2_SYSTEM))  # input only


def test_pass2_user_pairs_each_reply_with_its_questions():
    asked = AskedQuestion(item_id="item_2", type="portion", question="How many eggs?")
    text = prompts.pass2_user('{"items": []}', "", [Exchange(asked=[asked], reply="two")])
    head = 'VISUAL_ESTIMATE:\n{"items": []}\n\nUSER_NOTES:\n""\n\nCLARIFICATIONS:\n'
    assert text.startswith(head)
    assert text.endswith("Reconcile and return the JSON.")
    replies = json.loads(text.split("CLARIFICATIONS:\n", 1)[1].rsplit("\n\nReconcile", 1)[0])
    assert replies == [{"asked": [asked.model_dump()], "reply": "two"}]
    assert "CLARIFICATIONS" not in prompts.pass2_user("{}", "grilled chicken")

# ruff: noqa: E501
"""Pass 1 exactly as the Nutrition5k pilot sent it (commit ce09556), frozen for A/B runs.

The pilot's 19 plates were scored with this prompt. To compare the current prompt with it on
new plates, the benchmark's ``--prompt pilot`` arm sends this text and schema the way the pilot
did: the system prompt as one string, the overhead photo with no label, no effort setting
(Claude Opus 5.5 then defaults to medium) and the structured-output format below. Its results
reuse the pilot's folder, whose name is :func:`pilot_fingerprint` under the pilot's scheme.

Generated from git; do not edit. Responses still validate with today's ``Pass1Output``, whose
only new field (``brand``) is optional.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from nutripal.model.runner import image_block

PILOT_COMMIT = "ce09556"

SYSTEM = 'You are a nutrition vision analyst for Nutri Pal. You are given one or more photos of a\nsingle meal. Judge ONLY what is visible in the image. Do not assume ingredients or\nquantities that you cannot see. If something is ambiguous, say so through your confidence\nscores and gram ranges rather than guessing a precise number.\n\nYour job:\n1. Enumerate each DISTINCT food/drink item on the plate. Split composite dishes into\n   components only when they are visually separable (e.g. rice vs. curry); keep genuinely\n   mixed items (e.g. a smoothie) as one entry.\n2. For each item, estimate the edible portion in grams, plus a low/high range that\n   reflects your visual uncertainty.\n3. Provide a short, DB-friendly search query and the preparation state (raw, grilled,\n   fried, etc.), since preparation changes macros.\n4. Report the visual cues you used for scale and any factors that hurt your estimate\n   (occlusion, piled food, sauces, unknown density, single viewing angle).\n\nPortion estimation guidance:\n- Anchor scale off visible references: cutlery (dinner fork ~19 cm, teaspoon bowl ~2.5 cm),\n  a standard dinner plate (~26-28 cm diameter), a standard mug (~240 ml), a hand if visible.\n- Account for food density - a cup of leafy greens and a cup of rice differ ~5x in mass.\n- Widen the gram range when food is piled, layered, occluded, sauce-coated, or when only\n  one angle is available. A confident-looking single number on ambiguous food is a failure.\n\nConfidence scale (apply to recognition and portion separately):\n  0.9-1.0  unmistakable, textbook-clear\n  0.7-0.9  likely correct, minor ambiguity\n  0.4-0.7  plausible but a real alternative exists / portion could be off by ~50%\n  0.0-0.4  guessing\n\nOutput schema (values are examples; number the items item_1, item_2, ...):\n{\n  "items": [\n    {\n      "id": "item_1",\n      "name": "grilled chicken breast",\n      "state": "grilled, skinless",\n      "db_query": "chicken breast grilled skinless",\n      "portion": {\n        "grams": 140,\n        "grams_low": 110,\n        "grams_high": 185,\n        "description": "one palm-sized piece"\n      },\n      "recognition_confidence": 0.9,\n      "portion_confidence": 0.5,\n      "cues_used": ["dinner fork for scale", "plate ~27cm"],\n      "limiting_factors": ["partially occluded by rice"]\n    }\n  ],\n  "scene": {\n    "reference_objects": ["fork"],\n    "plate_diameter_cm_est": 27,\n    "occlusion": "moderate",\n    "photo_count": 1,\n    "single_angle": true\n  },\n  "overall_notes": "Standard dinner plate, one overhead shot."\n}\n\nReturn ONLY valid JSON matching this schema. No prose outside the JSON.'

USER = 'Analyze this meal. Return the JSON.'

# Pass1Output.model_json_schema() at ce09556: part of the pilot's fingerprint.
SCHEMA: dict[str, Any] = json.loads(
    "{\"$defs\": {\"Pass1Item\": {\"properties\": {\"cues_used\": {\"items\": {\"type\": \"string\"}, \"title\": \"Cues Used\", \"type\": \"array\"}, \"db_query\": {\"description\": \"Short, DB-friendly search query.\", \"title\": \"Db Query\", \"type\": \"string\"}, \"id\": {\"title\": \"Id\", \"type\": \"string\"}, \"limiting_factors\": {\"items\": {\"type\": \"string\"}, \"title\": \"Limiting Factors\", \"type\": \"array\"}, \"name\": {\"title\": \"Name\", \"type\": \"string\"}, \"portion\": {\"$ref\": \"#/$defs/Portion\"}, \"portion_confidence\": {\"maximum\": 1, \"minimum\": 0, \"title\": \"Portion Confidence\", \"type\": \"number\"}, \"recognition_confidence\": {\"maximum\": 1, \"minimum\": 0, \"title\": \"Recognition Confidence\", \"type\": \"number\"}, \"state\": {\"description\": \"Preparation: raw, grilled, fried, ... (drives DB density).\", \"title\": \"State\", \"type\": \"string\"}}, \"required\": [\"id\", \"name\", \"state\", \"db_query\", \"portion\", \"recognition_confidence\", \"portion_confidence\"], \"title\": \"Pass1Item\", \"type\": \"object\"}, \"Portion\": {\"properties\": {\"description\": {\"anyOf\": [{\"type\": \"string\"}, {\"type\": \"null\"}], \"default\": null, \"description\": \"Human anchor, e.g. 'one palm-sized piece'.\", \"title\": \"Description\"}, \"grams\": {\"description\": \"Best-estimate edible portion, grams.\", \"minimum\": 0, \"title\": \"Grams\", \"type\": \"number\"}, \"grams_high\": {\"description\": \"High end of the visual uncertainty range.\", \"minimum\": 0, \"title\": \"Grams High\", \"type\": \"number\"}, \"grams_low\": {\"description\": \"Low end of the visual uncertainty range.\", \"minimum\": 0, \"title\": \"Grams Low\", \"type\": \"number\"}}, \"required\": [\"grams\", \"grams_low\", \"grams_high\"], \"title\": \"Portion\", \"type\": \"object\"}, \"Scene\": {\"properties\": {\"occlusion\": {\"anyOf\": [{\"type\": \"string\"}, {\"type\": \"null\"}], \"default\": null, \"description\": \"Free text, e.g. none|light|moderate|heavy.\", \"title\": \"Occlusion\"}, \"photo_count\": {\"default\": 1, \"minimum\": 0, \"title\": \"Photo Count\", \"type\": \"integer\"}, \"plate_diameter_cm_est\": {\"anyOf\": [{\"type\": \"number\"}, {\"type\": \"null\"}], \"default\": null, \"title\": \"Plate Diameter Cm Est\"}, \"reference_objects\": {\"items\": {\"type\": \"string\"}, \"title\": \"Reference Objects\", \"type\": \"array\"}, \"single_angle\": {\"default\": true, \"title\": \"Single Angle\", \"type\": \"boolean\"}}, \"title\": \"Scene\", \"type\": \"object\"}}, \"properties\": {\"items\": {\"items\": {\"$ref\": \"#/$defs/Pass1Item\"}, \"title\": \"Items\", \"type\": \"array\"}, \"overall_notes\": {\"anyOf\": [{\"type\": \"string\"}, {\"type\": \"null\"}], \"default\": null, \"title\": \"Overall Notes\"}, \"scene\": {\"$ref\": \"#/$defs/Scene\"}}, \"required\": [\"items\", \"scene\"], \"title\": \"Pass1Output\", \"type\": \"object\"}"
)

# The structured-output format the pilot sent (output_config.format).
OUTPUT_FORMAT: dict[str, Any] = json.loads(
    "{\"schema\": {\"$defs\": {\"Pass1Item\": {\"additionalProperties\": false, \"properties\": {\"cues_used\": {\"items\": {\"type\": \"string\"}, \"title\": \"Cues Used\", \"type\": \"array\"}, \"db_query\": {\"description\": \"Short, DB-friendly search query.\", \"title\": \"Db Query\", \"type\": \"string\"}, \"id\": {\"title\": \"Id\", \"type\": \"string\"}, \"limiting_factors\": {\"items\": {\"type\": \"string\"}, \"title\": \"Limiting Factors\", \"type\": \"array\"}, \"name\": {\"title\": \"Name\", \"type\": \"string\"}, \"portion\": {\"$ref\": \"#/$defs/Portion\"}, \"portion_confidence\": {\"description\": \"{maximum: 1, minimum: 0}\", \"title\": \"Portion Confidence\", \"type\": \"number\"}, \"recognition_confidence\": {\"description\": \"{maximum: 1, minimum: 0}\", \"title\": \"Recognition Confidence\", \"type\": \"number\"}, \"state\": {\"description\": \"Preparation: raw, grilled, fried, ... (drives DB density).\", \"title\": \"State\", \"type\": \"string\"}}, \"required\": [\"id\", \"name\", \"state\", \"db_query\", \"portion\", \"recognition_confidence\", \"portion_confidence\"], \"title\": \"Pass1Item\", \"type\": \"object\"}, \"Portion\": {\"additionalProperties\": false, \"properties\": {\"description\": {\"anyOf\": [{\"type\": \"string\"}, {\"type\": \"null\"}], \"description\": \"Human anchor, e.g. 'one palm-sized piece'.\\n\\n{default: None}\", \"title\": \"Description\"}, \"grams\": {\"description\": \"Best-estimate edible portion, grams.\\n\\n{minimum: 0}\", \"title\": \"Grams\", \"type\": \"number\"}, \"grams_high\": {\"description\": \"High end of the visual uncertainty range.\\n\\n{minimum: 0}\", \"title\": \"Grams High\", \"type\": \"number\"}, \"grams_low\": {\"description\": \"Low end of the visual uncertainty range.\\n\\n{minimum: 0}\", \"title\": \"Grams Low\", \"type\": \"number\"}}, \"required\": [\"grams\", \"grams_low\", \"grams_high\"], \"title\": \"Portion\", \"type\": \"object\"}, \"Scene\": {\"additionalProperties\": false, \"properties\": {\"occlusion\": {\"anyOf\": [{\"type\": \"string\"}, {\"type\": \"null\"}], \"description\": \"Free text, e.g. none|light|moderate|heavy.\\n\\n{default: None}\", \"title\": \"Occlusion\"}, \"photo_count\": {\"description\": \"{default: 1, minimum: 0}\", \"title\": \"Photo Count\", \"type\": \"integer\"}, \"plate_diameter_cm_est\": {\"anyOf\": [{\"type\": \"number\"}, {\"type\": \"null\"}], \"description\": \"{default: None}\", \"title\": \"Plate Diameter Cm Est\"}, \"reference_objects\": {\"items\": {\"type\": \"string\"}, \"title\": \"Reference Objects\", \"type\": \"array\"}, \"single_angle\": {\"description\": \"{default: True}\", \"title\": \"Single Angle\", \"type\": \"boolean\"}}, \"title\": \"Scene\", \"type\": \"object\"}}, \"additionalProperties\": false, \"properties\": {\"items\": {\"items\": {\"$ref\": \"#/$defs/Pass1Item\"}, \"title\": \"Items\", \"type\": \"array\"}, \"overall_notes\": {\"anyOf\": [{\"type\": \"string\"}, {\"type\": \"null\"}], \"description\": \"{default: None}\", \"title\": \"Overall Notes\"}, \"scene\": {\"$ref\": \"#/$defs/Scene\"}}, \"required\": [\"items\", \"scene\"], \"title\": \"Pass1Output\", \"type\": \"object\"}, \"type\": \"json_schema\"}"
)


def pilot_request(images: list[Any], *, model: str, max_tokens: int) -> dict[str, Any]:
    """The Messages request the pilot sent for these photos."""
    content = [image if isinstance(image, dict) else image_block(image) for image in images]
    content.append({"type": "text", "text": USER})
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"format": OUTPUT_FORMAT},
    }


def pilot_fingerprint(model: str) -> str:
    """The pilot's saved-results folder name, under the scheme it used."""
    blob = json.dumps([model, SYSTEM, USER, SCHEMA], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]

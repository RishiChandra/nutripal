"""Thin Anthropic runner: one function to execute a single prompted pass.

Keeps the model layer minimal - build content blocks, call the Messages API, pull the text,
validate it against the pass's Pydantic schema. Structured-output enforcement can be layered
on later; for now we ask for JSON and parse defensively.

The client is injectable so tests never touch the network.
"""
from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from nutripal.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


def make_client(settings: Settings | None = None, api_key: str | None = None):
    """Construct an Anthropic client. With no key given, the SDK resolves env / CLI profile."""
    import anthropic  # imported lazily so the deterministic layer needs no SDK

    settings = settings or get_settings()
    key = api_key or settings.anthropic_api_key
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


def image_block(source: str | Path | bytes, media_type: str | None = None) -> dict[str, Any]:
    """Build a base64 image content block from a file path or raw bytes."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = path.read_bytes()
        media_type = media_type or mimetypes.guess_type(path.name)[0] or "image/jpeg"
    else:
        data = source
        media_type = media_type or "image/jpeg"
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type,
            "data": base64.standard_b64encode(data).decode("utf-8"),
        },
    }


def _text_of(response: Any) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


def _extract_json(text: str) -> str:
    """Slice the outermost JSON object, tolerating code fences or stray prose around it."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in model output: {text[:200]!r}")
    return text[start : end + 1]


def run_pass(
    *,
    model: str,
    system: str,
    user: str,
    schema: type[T],
    images: list[Any] | None = None,
    client: Any | None = None,
    settings: Settings | None = None,
    max_tokens: int | None = None,
) -> T:
    """Run one pass and return the parsed schema instance.

    ``images`` are attached before the text (Pass 1 only); each entry may be a ready content
    block, a file path, or raw bytes.
    """
    settings = settings or get_settings()
    client = client or make_client(settings)
    max_tokens = max_tokens or settings.max_tokens

    content: list[dict[str, Any]] = []
    for img in images or []:
        content.append(img if isinstance(img, dict) else image_block(img))
    content.append({"type": "text", "text": user})

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": content}],
    )
    return schema.model_validate_json(_extract_json(_text_of(response)))

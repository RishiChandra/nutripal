"""Thin Anthropic runner: one function to execute a single prompted pass.

Keeps the model layer minimal - build content blocks, call the Messages API, pull the text,
validate it against the pass's Pydantic schema. Every call uses structured outputs
(``output_config.format`` built from that schema), so the API returns JSON in the right shape;
the text is still parsed defensively and validated, since some constraints (e.g. grams_low <=
grams_high) are only checked in Pydantic.

On models that support it, each call opts into the API's server-side refusal fallback: if the
model declines, the API re-runs the same request on a fallback model inside the same call. A
pass that still ends in a refusal, or runs out of output tokens, raises :class:`PassError`
rather than failing later as unparseable JSON.

The client is injectable so tests never touch the network.
"""
from __future__ import annotations

import base64
import functools
import mimetypes
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from nutripal.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

# Image media types the Messages API accepts. iPhone HEIC photos must be converted first.
SUPPORTED_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})

# Models documented to accept server-side refusal fallbacks; the parameter is sent only to these.
FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
    }
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class PassError(RuntimeError):
    """A pass ended without usable output: the model declined, or ran out of output tokens."""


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
    if media_type not in SUPPORTED_IMAGE_TYPES:
        raise ValueError(
            f"Unsupported image type {media_type!r}: the API takes JPEG, PNG, GIF or WebP. "
            "Convert it first, e.g. `sips -s format jpeg photo.heic --out photo.jpg` on macOS."
        )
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


@functools.cache
def json_format(schema: type[BaseModel]) -> dict[str, Any]:
    """Structured-output format for ``schema``, in the subset of JSON Schema the API accepts."""
    from anthropic import transform_schema  # lazy, like make_client

    return {"type": "json_schema", "schema": transform_schema(schema)}


def build_request(
    *,
    model: str,
    system: str,
    user: str,
    schema: type[BaseModel],
    max_tokens: int,
    images: list[Any] | None = None,
    effort: str | None = None,
    cache_system: bool = False,
) -> dict[str, Any]:
    """The Messages API request for one pass, without sending it.

    ``images`` go before the text; each entry may be a ready content block, a file path, or raw
    bytes. ``effort`` is left out when None. ``cache_system`` marks the system prompt as a
    prompt-cache prefix, for many requests that share it (a benchmark batch).
    """
    content: list[dict[str, Any]] = []
    for img in images or []:
        content.append(img if isinstance(img, dict) else image_block(img))
    content.append({"type": "text", "text": user})

    output_config: dict[str, Any] = {"format": json_format(schema)}
    if effort:
        output_config["effort"] = effort
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": (
            [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            if cache_system
            else system
        ),
        "messages": [{"role": "user", "content": content}],
        "output_config": output_config,
    }


def send(request: dict[str, Any], *, client: Any, settings: Settings) -> Any:
    """Send one request; on models that support it, with the server-side refusal fallback."""
    if settings.refusal_fallback and request["model"] in FALLBACK_MODELS:
        return client.beta.messages.create(**request, betas=[FALLBACK_BETA], fallbacks="default")
    return client.messages.create(**request)


def parse_output(response: Any, schema: type[T], *, model: str, max_tokens: int) -> T:
    """The pass's output from a response, or :class:`PassError` if the model declined or ran
    out of output tokens. Works on a batch result's ``message`` too."""
    stop_reason = getattr(response, "stop_reason", None)
    if stop_reason == "refusal":
        category = getattr(getattr(response, "stop_details", None), "category", None)
        raise PassError(f"{model} declined the request (refusal category: {category}).")
    if stop_reason == "max_tokens":
        raise PassError(
            f"{model} hit max_tokens={max_tokens} before finishing; raise MAX_TOKENS in .env."
        )
    return schema.model_validate_json(_extract_json(_text_of(response)))


def run_request(
    request: dict[str, Any],
    schema: type[T],
    *,
    client: Any | None = None,
    settings: Settings | None = None,
) -> T:
    """Send a request built by :func:`build_request` and return the parsed schema instance."""
    settings = settings or get_settings()
    client = client or make_client(settings)
    response = send(request, client=client, settings=settings)
    return parse_output(response, schema, model=request["model"], max_tokens=request["max_tokens"])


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
    effort: str | None = None,
) -> T:
    """Run one pass and return the parsed schema instance.

    ``images`` are attached before the text (Pass 1 only); each entry may be a ready content
    block, a file path, or raw bytes. Raises :class:`PassError` when the model declines or
    hits ``max_tokens``.
    """
    settings = settings or get_settings()
    request = build_request(
        model=model,
        system=system,
        user=user,
        schema=schema,
        max_tokens=max_tokens or settings.max_tokens,
        images=images,
        effort=effort,
    )
    return run_request(request, schema, client=client, settings=settings)

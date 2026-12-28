"""Model layer (Phase 2): the three prompted passes over one multimodal model.

Each pass is a single Messages API call whose model id is configurable per pass
(``Settings.model_for``). Deterministic code from :mod:`nutripal.nutrition` runs between them.
"""
from __future__ import annotations

from . import prompts
from .passes import pass1_request, photo_blocks, run_pass1, run_pass2, run_pass3
from .runner import (
    PassError,
    build_request,
    image_block,
    make_client,
    parse_output,
    run_pass,
    run_request,
)

__all__ = [
    "PassError",
    "build_request",
    "parse_output",
    "run_request",
    "pass1_request",
    "photo_blocks",
    "run_pass",
    "run_pass1",
    "run_pass2",
    "run_pass3",
    "image_block",
    "make_client",
    "prompts",
]

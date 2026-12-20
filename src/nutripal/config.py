"""Runtime configuration for Nutri Pal.

Secrets come from the environment or a local ``.env`` (never committed). Field names map to
upper-cased env vars, so ``anthropic_api_key`` reads ``ANTHROPIC_API_KEY`` - the same variable
the Anthropic SDK picks up natively.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- credentials ---
    usda_fdc_api_key: str | None = Field(
        default=None, description="USDA FoodData Central key (free)."
    )
    anthropic_api_key: str | None = Field(
        default=None, description="Also read natively by the Anthropic SDK."
    )

    # --- models (each pass independently configurable) ---
    default_model: str = Field(
        default="claude-opus-5-5",
        description="Fallback model for any pass that does not set its own.",
    )
    pass1_model: str | None = Field(default=None, description="Blind vision pass.")
    pass2_model: str | None = Field(default=None, description="Reconcile-with-notes pass.")
    pass3_model: str | None = Field(default=None, description="Clarification-gate pass.")
    max_tokens: int = Field(default=16000, description="Per-call output cap (non-streaming safe).")
    refusal_fallback: bool = Field(
        default=True,
        description="On models that support it, let the API re-run a declined request on a "
        "fallback model (server-side fallbacks beta).",
    )

    def model_for(self, pass_name: Literal["pass1", "pass2", "pass3"]) -> str:
        """Resolve the model id for a pass: per-pass override first, then the shared default."""
        override = {
            "pass1": self.pass1_model,
            "pass2": self.pass2_model,
            "pass3": self.pass3_model,
        }[pass_name]
        return override or self.default_model

    # --- deterministic layer ---
    cache_path: Path = Field(
        default=Path(".cache/nutrition.sqlite"),
        description="On-disk nutrition cache keyed on (db_query, state).",
    )
    swing_aggregation: Literal["linear", "quadrature"] = Field(
        default="linear",
        description="Linear = conservative worst case; switch to quadrature if the gate over-asks.",
    )


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton. Call ``get_settings.cache_clear()`` in tests to reload."""
    return Settings()

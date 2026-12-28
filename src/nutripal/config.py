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

PassName = Literal["pass1", "pass2", "pass3"]
EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]
EffortSetting = Literal["low", "medium", "high", "xhigh", "max", "none"]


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

    # Effort is sent on every call so results don't depend on a model's default (Claude Opus 5.5
    # defaults to "medium", Claude Opus 5 to "high"). "none" leaves the parameter out, for a model
    # that doesn't take it.
    default_effort: EffortSetting = Field(
        default="medium", description="Effort for any pass that does not set its own."
    )
    pass1_effort: EffortSetting | None = Field(default=None, description="Blind vision pass.")
    pass2_effort: EffortSetting | None = Field(default=None, description="Reconcile pass.")
    pass3_effort: EffortSetting | None = Field(default=None, description="Question wording.")

    def model_for(self, pass_name: PassName) -> str:
        """Resolve the model id for a pass: per-pass override first, then the shared default."""
        override = {
            "pass1": self.pass1_model,
            "pass2": self.pass2_model,
            "pass3": self.pass3_model,
        }[pass_name]
        return override or self.default_model

    def effort_for(self, pass_name: PassName) -> EffortLevel | None:
        """The effort a pass runs at: its own setting first, then the shared default."""
        override = {
            "pass1": self.pass1_effort,
            "pass2": self.pass2_effort,
            "pass3": self.pass3_effort,
        }[pass_name]
        effort = override if override is not None else self.default_effort
        return None if effort == "none" else effort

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

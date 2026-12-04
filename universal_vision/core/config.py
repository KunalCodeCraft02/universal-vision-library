"""Validated application configuration."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class VisionConfig(BaseModel):
    """Core runtime settings. Model paths are opt-in and never downloaded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    log_level: str = "INFO"
    log_file: Path | None = None
    model_directory: Path | None = None
    max_entities: int = Field(default=500, ge=1)
    max_rule_depth: int = Field(default=32, ge=1)

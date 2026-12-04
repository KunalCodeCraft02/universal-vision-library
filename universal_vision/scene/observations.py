"""Timestamped observations and normalized image geometry."""

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Any


def _unit_interval(value: float) -> bool:
    return math.isfinite(value) and 0.0 <= value <= 1.0


class BoundingBox(BaseModel):
    """Axis-aligned box using normalized image coordinates in [0, 1]."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @model_validator(mode="after")
    def validate_bounds(self) -> "BoundingBox":
        values = (self.x_min, self.y_min, self.x_max, self.y_max)
        if not all(_unit_interval(value) for value in values):
            raise ValueError("Bounding box coordinates must be finite and within [0, 1]")
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("Bounding box minimums must be less than maximums")
        return self


class Landmark(BaseModel):
    """A named point in normalized image coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    x: float
    y: float
    z: float | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    visibility: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    presence: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_coordinates(self) -> "Landmark":
        if not _unit_interval(self.x) or not _unit_interval(self.y):
            raise ValueError("Normalized landmark x and y must be finite and within [0, 1]")
        if self.z is not None and not math.isfinite(self.z):
            raise ValueError("Landmark z must be finite when supplied")
        return self


class Observation(BaseModel):
    """One entity observation at a monotonic timestamp."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str = Field(min_length=1)
    timestamp: float = Field(ge=0.0, allow_inf_nan=False)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    source: str = Field(min_length=1)
    attributes: dict[str, Any] = Field(default_factory=dict)
    bounding_box: BoundingBox | None = None
    landmarks: tuple[Landmark, ...] = ()
    landmark_topology: str | None = None

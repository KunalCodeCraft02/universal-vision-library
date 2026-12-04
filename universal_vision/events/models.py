"""Immutable event payloads and dispatch reports."""

from pydantic import BaseModel, ConfigDict, Field


class VisionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    timestamp: float = Field(ge=0.0, allow_inf_nan=False)
    entity_ids: tuple[str, ...] = ()
    data: dict[str, object] = Field(default_factory=dict)


class DispatchReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    delivered: int = Field(ge=0)
    failed: int = Field(ge=0)
    errors: tuple[str, ...] = ()

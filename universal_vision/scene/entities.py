"""Universal detected entity contract."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class EntityType(StrEnum):
    PERSON = "person"
    HAND = "hand"
    FACE = "face"
    BODY = "body"
    OBJECT = "object"
    UNKNOWN = "unknown"


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str = Field(min_length=1)
    entity_type: EntityType
    tracking_id: str | None = Field(default=None, min_length=1)
    label: str | None = None

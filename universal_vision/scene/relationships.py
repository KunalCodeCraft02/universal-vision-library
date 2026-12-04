"""Typed links between entities in one scene snapshot."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RelationshipType(StrEnum):
    NEAR = "near"
    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    ABOVE = "above"
    BELOW = "below"
    PART_OF = "part_of"
    INTERACTING_WITH = "interacting_with"
    TOUCHING = "touching"
    ORIENTED_TOWARD = "oriented_toward"
    INSIDE = "inside"


class Relationship(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    subject_id: str = Field(min_length=1)
    object_id: str = Field(min_length=1)
    relationship_type: RelationshipType
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    source: str = Field(min_length=1)

    @model_validator(mode="after")
    def distinct_entities(self) -> "Relationship":
        if self.subject_id == self.object_id:
            raise ValueError("A relationship must refer to two distinct entities")
        return self

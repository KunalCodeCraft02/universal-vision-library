"""Immutable normalized scene snapshot."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from universal_vision.scene.entities import Entity
from universal_vision.scene.observations import Observation
from universal_vision.scene.relationships import Relationship


class SceneState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    frame_id: str = Field(min_length=1)
    timestamp: float = Field(ge=0.0, allow_inf_nan=False)
    entities: tuple[Entity, ...] = ()
    observations: tuple[Observation, ...] = ()
    relationships: tuple[Relationship, ...] = ()

    @model_validator(mode="after")
    def validate_references(self) -> "SceneState":
        entity_ids = [entity.entity_id for entity in self.entities]
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("Entity IDs must be unique within a scene")
        known = set(entity_ids)
        observation_ids = {observation.entity_id for observation in self.observations}
        if not observation_ids.issubset(known):
            raise ValueError("Every observation must reference an entity in this scene")
        for relationship in self.relationships:
            if relationship.subject_id not in known or relationship.object_id not in known:
                raise ValueError("Every relationship must reference entities in this scene")
        if any(observation.timestamp != self.timestamp for observation in self.observations):
            raise ValueError("Observation timestamps must match their scene snapshot")
        return self

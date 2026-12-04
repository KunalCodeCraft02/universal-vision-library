import pytest
from pydantic import ValidationError

from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import BoundingBox, Landmark, Observation
from universal_vision.scene.relationships import Relationship, RelationshipType
from universal_vision.scene.scene_state import SceneState


def test_entity_creation_with_tracking_id() -> None:
    entity = Entity(entity_id="person-1", entity_type=EntityType.PERSON, tracking_id="track-9")
    assert entity.entity_id == "person-1"
    assert entity.tracking_id == "track-9"


def test_observation_creation_and_normalized_geometry() -> None:
    observation = Observation(
        entity_id="hand-1", timestamp=1.5, confidence=0.8, source="test",
        bounding_box=BoundingBox(x_min=0.1, y_min=0.2, x_max=0.7, y_max=0.9),
        landmarks=(Landmark(name="wrist", x=0.3, y=0.4, confidence=0.9),),
    )
    assert observation.landmarks[0].name == "wrist"


def test_invalid_coordinates_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Landmark(name="bad", x=1.1, y=0.2, confidence=0.9)
    with pytest.raises(ValidationError):
        BoundingBox(x_min=0.6, y_min=0.1, x_max=0.5, y_max=0.9)


@pytest.mark.parametrize("confidence", [-0.01, 1.01, float("nan")])
def test_invalid_confidence_values_are_rejected(confidence: float) -> None:
    with pytest.raises(ValidationError):
        Observation(entity_id="e1", timestamp=0, confidence=confidence, source="test")


@pytest.mark.parametrize("field", ["entity_id"])
def test_missing_entity_ids_are_rejected(field: str) -> None:
    values = {"timestamp": 0, "confidence": 0.5, "source": "test"}
    with pytest.raises(ValidationError):
        Observation(**values)
    with pytest.raises(ValidationError):
        Entity(entity_type=EntityType.PERSON)


def test_scene_state_creation_and_references() -> None:
    entity = Entity(entity_id="person-1", entity_type=EntityType.PERSON)
    observation = Observation(entity_id="person-1", timestamp=2.0, confidence=0.99, source="fixture")
    scene = SceneState(frame_id="frame-2", timestamp=2.0, entities=(entity,), observations=(observation,))
    assert scene.entities[0] == entity


def test_relationship_validation_and_scene_reference_validation() -> None:
    with pytest.raises(ValidationError):
        Relationship(subject_id="e1", object_id="e1", relationship_type=RelationshipType.NEAR,
                     confidence=0.8, source="test")
    entities = (Entity(entity_id="e1", entity_type=EntityType.PERSON),
                Entity(entity_id="e2", entity_type=EntityType.OBJECT))
    relation = Relationship(subject_id="e1", object_id="e2", relationship_type=RelationshipType.NEAR,
                            confidence=0.7, source="test")
    scene = SceneState(frame_id="f1", timestamp=0, entities=entities, relationships=(relation,))
    assert scene.relationships == (relation,)
    with pytest.raises(ValidationError):
        SceneState(frame_id="f2", timestamp=0, entities=(entities[0],), relationships=(relation,))

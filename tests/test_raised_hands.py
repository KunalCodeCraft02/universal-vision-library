import io
import json
import math

import numpy as np
import pytest
from pydantic import ValidationError

from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.mock import MockLLMProvider
from universal_vision.ai.models import PerceptionModule
from universal_vision.ai.parser import InstructionParser
from universal_vision.config import VisionConfig
from universal_vision.core.exceptions import UnsupportedInstructionError
from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.recognition.raised_hands import (
    POSE_33_ORDER, RaisedHandClassification, RaisedHandRecognitionJSONL,
    RaisedHandRecognizer, RaisedHandRecognizerConfig, RaisedHandStatus,
    RaisedHandUnknownReason,
)
from universal_vision.rules.compiler import compile_rule
from universal_vision.rules.evaluator import RuleEvaluator
from universal_vision.rules.schema import RuleDefinition
from universal_vision.rules.validator import validate_rule
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import BoundingBox, Landmark, Observation
from universal_vision.scene.scene_state import SceneState


def pose_observation(*, left="raised", right="lowered", omit=(), quality=0.9,
                     coordinate_space="normalized_image", topology="pose_33",
                     overrides=None, source="synthetic_pose"):
    coordinates = {
        "left_shoulder": (.35, .40), "right_shoulder": (.65, .40),
        "left_wrist": (.25, .20 if left == "raised" else .70),
        "right_wrist": (.75, .20 if right == "raised" else .70),
    }
    overrides = overrides or {}
    landmarks = []
    for index, name in enumerate(POSE_33_ORDER):
        if name in omit:
            continue
        x, y = coordinates.get(name, (.5, .5))
        x, y = overrides.get(name, (x, y))
        landmarks.append(Landmark(name=name, x=x, y=y, confidence=quality, visibility=quality))
    return Observation(entity_id="person-1", timestamp=1.0, source=source,
                       attributes={"coordinate_space": coordinate_space},
                       landmarks=tuple(landmarks), landmark_topology=topology)


def body_entity(entity_id="person-1", tracking_id="track-1", kind=EntityType.BODY):
    return Entity(entity_id=entity_id, entity_type=kind, tracking_id=tracking_id)


def recognize(observation, *, entity=None, stream_id="camera-1", recognizer=None):
    return (recognizer or RaisedHandRecognizer()).recognize(
        entity or body_entity(), observation, stream_id=stream_id)


@pytest.mark.parametrize("left,right,expected", [
    ("raised", "lowered", RaisedHandClassification.LEFT),
    ("lowered", "raised", RaisedHandClassification.RIGHT),
    ("raised", "raised", RaisedHandClassification.BOTH),
    ("lowered", "lowered", RaisedHandClassification.NONE),
])
def test_deterministic_left_right_both_none_classifications(left, right, expected):
    result = recognize(pose_observation(left=left, right=right))
    assert result.classification == expected
    assert result.left_hand.status == (RaisedHandStatus.MATCH if left == "raised" else RaisedHandStatus.NO_MATCH)
    assert result.right_hand.status == (RaisedHandStatus.MATCH if right == "raised" else RaisedHandStatus.NO_MATCH)
    assert result.left_hand.minimum_vertical_margin == pytest.approx(.05)


@pytest.mark.parametrize("missing,side", [
    ("left_wrist", "left_hand"), ("right_wrist", "right_hand"),
    ("left_shoulder", "left_hand"), ("right_shoulder", "right_hand"),
])
def test_missing_required_landmark_produces_side_unknown(missing, side):
    result = recognize(pose_observation(omit={missing}))
    assert getattr(result, side).status == RaisedHandStatus.UNKNOWN
    assert RaisedHandUnknownReason.MISSING_LANDMARK in getattr(result, side).reason_codes
    assert result.classification == RaisedHandClassification.UNKNOWN


@pytest.mark.parametrize("field,reason", [
    ("visibility", RaisedHandUnknownReason.LOW_VISIBILITY),
    ("confidence", RaisedHandUnknownReason.LOW_CONFIDENCE),
])
def test_low_visibility_or_confidence_produces_unknown(field, reason):
    observation = pose_observation()
    points = tuple(item.model_copy(update={field: .2}) if item.name == "left_wrist" else item
                   for item in observation.landmarks)
    result = recognize(observation.model_copy(update={"landmarks": points}))
    assert result.left_hand.status == RaisedHandStatus.UNKNOWN
    assert reason in result.left_hand.reason_codes


def test_unavailable_quality_does_not_produce_confident_side_state():
    observation = pose_observation()
    points = tuple(item.model_copy(update={"confidence": None, "visibility": None})
                   if item.name == "left_wrist" else item for item in observation.landmarks)
    result = recognize(observation.model_copy(update={"landmarks": points}))
    assert result.left_hand.status == RaisedHandStatus.UNKNOWN
    assert RaisedHandUnknownReason.MISSING_QUALITY in result.left_hand.reason_codes


@pytest.mark.parametrize("bad_value", [1.2, -0.1, float("nan"), float("inf")])
def test_invalid_or_non_finite_coordinates_return_unknown(bad_value):
    observation = pose_observation()
    raw = next(item for item in observation.landmarks if item.name == "left_wrist")
    invalid = Landmark.model_construct(name=raw.name, x=bad_value, y=raw.y,
                                       confidence=raw.confidence, visibility=raw.visibility)
    points = tuple(invalid if item.name == "left_wrist" else item for item in observation.landmarks)
    test_observation = Observation.model_construct(
        entity_id=observation.entity_id, timestamp=observation.timestamp, source=observation.source,
        attributes=dict(observation.attributes), landmarks=points, landmark_topology=observation.landmark_topology)
    result = recognize(test_observation)
    assert result.left_hand.status == RaisedHandStatus.UNKNOWN
    assert RaisedHandUnknownReason.INVALID_COORDINATE in result.left_hand.reason_codes
    assert result.left_hand.wrist.valid is False
    assert result.left_hand.wrist.x is None if not math.isfinite(bad_value) else result.left_hand.wrist.x == bad_value


def test_unsupported_topology_and_coordinate_space_are_unknown():
    bad_topology = recognize(pose_observation(topology="hand_21"))
    bad_space = recognize(pose_observation(coordinate_space="world"))
    assert RaisedHandUnknownReason.UNSUPPORTED_TOPOLOGY in bad_topology.left_hand.reason_codes
    assert RaisedHandUnknownReason.UNSUPPORTED_COORDINATE_SPACE in bad_space.right_hand.reason_codes
    assert bad_topology.classification == bad_space.classification == RaisedHandClassification.UNKNOWN


@pytest.mark.parametrize("left,right,candidate,expected", [
    (RaisedHandStatus.MATCH, RaisedHandStatus.UNKNOWN, "BOTH", RaisedHandStatus.UNKNOWN),
    (RaisedHandStatus.NO_MATCH, RaisedHandStatus.UNKNOWN, "BOTH", RaisedHandStatus.NO_MATCH),
    (RaisedHandStatus.MATCH, RaisedHandStatus.UNKNOWN, "NONE", RaisedHandStatus.NO_MATCH),
    (RaisedHandStatus.NO_MATCH, RaisedHandStatus.UNKNOWN, "NONE", RaisedHandStatus.UNKNOWN),
    (RaisedHandStatus.MATCH, RaisedHandStatus.NO_MATCH, "LEFT", RaisedHandStatus.MATCH),
    (RaisedHandStatus.UNKNOWN, RaisedHandStatus.NO_MATCH, "LEFT", RaisedHandStatus.UNKNOWN),
])
def test_candidate_aggregation_preserves_unknown_and_definitive_edges(left, right, candidate, expected):
    from universal_vision.recognition.raised_hands import _condition_status
    from universal_vision.recognition.raised_hands import RaisedHandClassification
    assert _condition_status(RaisedHandClassification(candidate), left, right) == expected


def test_unknown_side_aggregation_keeps_definitive_both_and_none_results():
    both_candidate_unknown = recognize(pose_observation(left="raised", right="lowered",
                                                         omit={"right_wrist"}))
    both_candidate_no = recognize(pose_observation(left="lowered", right="lowered",
                                                    omit={"right_wrist"}))
    status = lambda result, candidate: next(item.status for item in result.condition_results
                                              if item.classification == candidate)
    assert both_candidate_unknown.classification == RaisedHandClassification.UNKNOWN
    assert status(both_candidate_unknown, RaisedHandClassification.BOTH) == RaisedHandStatus.UNKNOWN
    assert status(both_candidate_unknown, RaisedHandClassification.NONE) == RaisedHandStatus.NO_MATCH
    assert status(both_candidate_no, RaisedHandClassification.BOTH) == RaisedHandStatus.NO_MATCH
    assert status(both_candidate_no, RaisedHandClassification.NONE) == RaisedHandStatus.UNKNOWN


def test_identity_metadata_and_evaluated_landmarks_are_preserved():
    entity = body_entity("body-77", "native-track-7", EntityType.PERSON)
    observation = pose_observation().model_copy(update={"entity_id": entity.entity_id})
    result = recognize(observation, entity=entity, stream_id="stream-east")
    assert (result.entity_id, result.tracking_id, result.stream_id) == ("body-77", "native-track-7", "stream-east")
    assert result.left_hand.wrist.name == "left_wrist"
    assert result.left_hand.wrist.topology_index == POSE_33_ORDER.index("left_wrist")
    assert result.source == "synthetic_pose"
    assert result.coordinate_space == "normalized_image"


def test_recognizer_rejects_entity_observation_identity_mismatch():
    with pytest.raises(ValueError, match="IDs must match"):
        recognize(pose_observation(), entity=body_entity("different-person", "track-1"))


def raised_rule(value="BOTH"):
    return RuleDefinition(rule_id="raised", condition={"kind": "CONDITION", "operator": "RAISED_HAND_IS",
        "entity_type": "body", "value": value})


@pytest.mark.parametrize("left,right,value,expected", [
    ("raised", "lowered", "LEFT", True), ("lowered", "raised", "RIGHT", True),
    ("raised", "raised", "BOTH", True), ("lowered", "lowered", "NONE", True),
    ("raised", "lowered", "BOTH", False),
])
def test_raised_hand_rule_evaluates_standard_result(left, right, value, expected):
    result = recognize(pose_observation(left=left, right=right))
    definition = raised_rule(value)
    assert validate_rule(definition) == definition
    rule = compile_rule(definition)
    entity = body_entity()
    observation = Observation(entity_id=entity.entity_id, timestamp=1, source="test",
                              attributes={"raised_hand_recognition": result.model_dump(mode="json")})
    scene = SceneState(frame_id="f0", timestamp=1, entities=(entity,), observations=(observation,))
    assert RuleEvaluator().evaluate(rule, scene)[0].matched is expected


@pytest.mark.parametrize("value", ["LEFT", "RIGHT", "BOTH", "NONE"])
def test_raised_hand_rule_values_are_closed_and_body_only(value):
    assert raised_rule(value).condition.value == value
    with pytest.raises(ValidationError):
        RuleDefinition(rule_id="bad", condition={"kind": "CONDITION", "operator": "RAISED_HAND_IS",
            "entity_type": "hand", "value": value})
    with pytest.raises(ValidationError):
        RuleDefinition(rule_id="bad", condition={"kind": "CONDITION", "operator": "RAISED_HAND_IS",
            "entity_type": "body", "value": "UNKNOWN"})


class FakePoseBackend:
    name = "fake_pose"

    def __init__(self, poses):
        self.poses = poses

    def initialize(self): pass
    def close(self): pass
    def get_capabilities(self):
        return DetectorCapabilities(entity_types=frozenset({EntityType.BODY}), landmarks=True,
            bounding_boxes=True, features=frozenset({"body.entities", "body.landmarks", "body.bounding_box"}))
    def process_frame(self, frame):
        detections = []
        for index, pose in enumerate(self.poses):
            landmarks = pose.landmarks
            detections.append(Detection(EntityType.BODY, "body", None,
                BoundingBox(x_min=.05 + index * .45, y_min=.1, x_max=.35 + index * .45, y_max=.95),
                landmarks, dict(pose.attributes), self.name, landmark_topology=pose.landmark_topology))
        return DetectionBatch(tuple(detections))


def test_multiple_people_keep_pose_and_stream_identity_independent():
    manager = PerceptionManager()
    manager.enable_raised_hand_recognition()
    backend = FakePoseBackend((pose_observation(left="raised", right="lowered"),
                               pose_observation(left="lowered", right="raised")))
    manager.register(backend)
    manager.enable(backend.name)
    scene = manager.process_frame(Frame(np.zeros((480, 640, 3), dtype=np.uint8), "f1", 1,
                                        stream_id="sports-camera"))
    records = [item.attributes["raised_hand_recognition"] for item in scene.observations]
    assert [item["classification"] for item in records] == ["LEFT", "RIGHT"]
    assert all(item["stream_id"] == "sports-camera" for item in records)
    assert scene.entities[0].tracking_id != scene.entities[1].tracking_id
    capabilities = CapabilityRegistry.from_perception_manager(manager)
    assert capabilities.has("body.raised_hands")


def test_raised_hand_capability_required_by_instruction_compiler():
    instruction = "Recognize when a person's left hand is raised"
    registry = CapabilityRegistry.builtin_mediapipe()
    unavailable = InstructionParser(MockLLMProvider([]), registry).parse(instruction)
    assert unavailable.disposition == "unsupported"
    registry.register("body.raised_hands", PerceptionModule.BODY, "pose based raised hand")
    payload = {"disposition": "ready", "rule": {"rule_id": "left", "condition": {
        "kind": "CONDITION", "operator": "RAISED_HAND_IS", "entity_type": "body", "value": "LEFT"}}}
    result = InstructionParser(MockLLMProvider([json.dumps(payload)]), registry).parse(instruction)
    assert result.disposition == "ready"
    assert "body.raised_hands" in result.requested_features


def test_jsonl_writes_independent_serializable_frame_results():
    entity = body_entity()
    recognition = recognize(pose_observation(left="raised", right="lowered"))
    observation = Observation(entity_id=entity.entity_id, timestamp=1, source="test",
        attributes={"raised_hand_recognition": recognition.model_dump(mode="json")})
    scene = SceneState(frame_id="f1", timestamp=1, entities=(entity,), observations=(observation,))
    output = io.StringIO()
    RaisedHandRecognitionJSONL(output).record_scene(3, scene)
    saved = json.loads(output.getvalue())
    assert saved["frame_number"] == 3
    assert saved["tracking_id"] == "track-1"
    assert saved["result"]["classification"] == "LEFT"


def test_public_config_keeps_recognition_explicitly_opt_in():
    assert not VisionConfig(instruction="find people").raised_hand_recognition
    config = VisionConfig(instruction="left hand raised", raised_hand_recognition=True)
    assert config.raised_hand_config.minimum_vertical_margin == pytest.approx(.05)

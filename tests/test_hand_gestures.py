import io
import json

import pytest
from pydantic import ValidationError

from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.mock import MockLLMProvider
from universal_vision.ai.models import PerceptionModule
from universal_vision.ai.parser import InstructionParser
from universal_vision.config import VisionConfig
from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.recognition.hand_features import FingerName, FingerState, HandFeatureRecognitionResult
from universal_vision.recognition.hand_gestures import (
    GestureRecognitionStatus, GestureUnknownReason, HandGesture, HandGestureRecognizer,
)
from universal_vision.recognition.hand_validation import HandGestureRecognitionJSONL
from universal_vision.rules.evaluator import RuleEvaluator
from universal_vision.rules.compiler import compile_rule
from universal_vision.rules.schema import RuleDefinition
from universal_vision.rules.validator import validate_rule
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Landmark, Observation
from universal_vision.scene.scene_state import SceneState


def feature_result(states, *, hand_id="hand-1", tracking_id="track-1", handedness="left",
                   topology="hand_21", supported=True):
    return HandFeatureRecognitionResult(
        entity_id=hand_id, tracking_id=tracking_id, handedness=handedness,
        finger_states=states,
        joint_angles={}, geometry_quality={finger.value: "valid" for finger in FingerName},
        source="synthetic", topology_id=topology, supported_topology=supported,
        coordinate_space="normalized_image", image_dimensions=(640, 480),
        geometry_coordinate_space="pixel_xy_local_wrist",
        per_landmark_confidence_available=False,
    )


def states(**overrides):
    result = {finger: FingerState.FOLDED for finger in FingerName}
    result.update({FingerName(key): FingerState(value) for key, value in overrides.items()})
    return result


@pytest.mark.parametrize("thumb", [FingerState.EXTENDED, FingerState.FOLDED, FingerState.UNKNOWN, None])
def test_peace_sign_matches_required_pattern_and_explicitly_ignores_thumb(thumb):
    values = states(index="EXTENDED", middle="EXTENDED", ring="FOLDED", pinky="FOLDED")
    if thumb is None:
        del values[FingerName.THUMB]
    else:
        values[FingerName.THUMB] = thumb
    result = HandGestureRecognizer().recognize(feature_result(values), HandGesture.PEACE_SIGN,
                                               stream_id="cam-a")
    assert result.status == GestureRecognitionStatus.MATCH
    assert result.ignored_fingers == (FingerName.THUMB,)
    assert FingerName.THUMB not in result.required_finger_states
    assert result.stream_id == "cam-a"


def test_peace_unknown_required_finger_is_unknown_not_match():
    result = HandGestureRecognizer().recognize(feature_result(states(
        index="EXTENDED", middle="UNKNOWN", ring="FOLDED", pinky="FOLDED")), HandGesture.PEACE_SIGN)
    assert result.status == GestureRecognitionStatus.UNKNOWN
    assert result.reason == GestureUnknownReason.REQUIRED_STATE_UNKNOWN
    assert any("middle=EXTENDED" in item for item in result.unmet_conditions)


@pytest.mark.parametrize("finger", ["middle", "ring", "pinky"])
def test_pointing_rejects_each_incorrectly_extended_required_finger(finger):
    values = states(index="EXTENDED", middle="FOLDED", ring="FOLDED", pinky="FOLDED")
    values[FingerName(finger)] = FingerState.EXTENDED
    result = HandGestureRecognizer().recognize(feature_result(values), HandGesture.POINTING)
    assert result.status == GestureRecognitionStatus.NO_MATCH
    assert result.reason == GestureUnknownReason.REQUIRED_STATE_MISMATCH


def test_pointing_correct_pattern_and_unknown_required_finger():
    recognizer = HandGestureRecognizer()
    good = recognizer.recognize(feature_result(states(
        index="EXTENDED", middle="FOLDED", ring="FOLDED", pinky="FOLDED")), HandGesture.POINTING)
    uncertain = recognizer.recognize(feature_result(states(
        index="EXTENDED", middle="FOLDED", ring="UNKNOWN", pinky="FOLDED")), HandGesture.POINTING)
    assert good.status == GestureRecognitionStatus.MATCH
    assert uncertain.status == GestureRecognitionStatus.UNKNOWN


def test_open_palm_requires_all_five_known_extended_states():
    recognizer = HandGestureRecognizer()
    all_extended = {finger: FingerState.EXTENDED for finger in FingerName}
    assert recognizer.recognize(feature_result(all_extended), HandGesture.OPEN_PALM).status == GestureRecognitionStatus.MATCH
    folded = dict(all_extended, **{})
    folded[FingerName.RING] = FingerState.FOLDED
    assert recognizer.recognize(feature_result(folded), HandGesture.OPEN_PALM).status == GestureRecognitionStatus.NO_MATCH
    unknown = dict(all_extended)
    unknown[FingerName.PINKY] = FingerState.UNKNOWN
    assert recognizer.recognize(feature_result(unknown), HandGesture.OPEN_PALM).status == GestureRecognitionStatus.UNKNOWN
    missing = dict(all_extended)
    del missing[FingerName.THUMB]
    result = recognizer.recognize(feature_result(missing), HandGesture.OPEN_PALM)
    assert result.status == GestureRecognitionStatus.UNKNOWN
    assert result.reason == GestureUnknownReason.REQUIRED_FINGER_MISSING


def test_invalid_topology_is_unknown_and_identity_metadata_is_preserved():
    values = states(index="EXTENDED", middle="EXTENDED", ring="FOLDED", pinky="FOLDED")
    result = HandGestureRecognizer().recognize(
        feature_result(values, hand_id="entity-9", tracking_id=None, handedness="right",
                       topology="unknown", supported=False), HandGesture.PEACE_SIGN)
    assert result.status == GestureRecognitionStatus.UNKNOWN
    assert result.reason == GestureUnknownReason.UNSUPPORTED_TOPOLOGY
    assert result.hand_id == "entity-9"
    assert result.tracking_id is None
    assert result.handedness == "right"


def test_result_is_frozen_and_config_keeps_static_gesture_opt_in():
    result = HandGestureRecognizer().recognize(feature_result(states(
        index="EXTENDED", middle="EXTENDED", ring="FOLDED", pinky="FOLDED")), HandGesture.PEACE_SIGN)
    with pytest.raises(ValidationError):
        result.status = GestureRecognitionStatus.NO_MATCH
    with pytest.raises(TypeError):
        result.required_finger_states[FingerName.THUMB] = FingerState.EXTENDED
    assert result.model_dump(mode="json")["status"] == "MATCH"
    assert VisionConfig(instruction="recognize a peace sign").hand_static_gestures is False
    assert VisionConfig(instruction="recognize a peace sign", hand_static_gestures=True).hand_static_gestures is True


def test_different_hands_are_independent_and_never_mix_states():
    recognizer = HandGestureRecognizer()
    peace = recognizer.recognize(feature_result(states(
        index="EXTENDED", middle="EXTENDED", ring="FOLDED", pinky="FOLDED",
    ), hand_id="h1", tracking_id="left-track", handedness="left"), HandGesture.PEACE_SIGN)
    pointing = recognizer.recognize(feature_result(states(
        index="EXTENDED", middle="FOLDED", ring="FOLDED", pinky="FOLDED",
    ), hand_id="h2", tracking_id="right-track", handedness="right"), HandGesture.POINTING)
    assert (peace.hand_id, peace.status, peace.handedness) == ("h1", GestureRecognitionStatus.MATCH, "left")
    assert (pointing.hand_id, pointing.status, pointing.handedness) == ("h2", GestureRecognitionStatus.MATCH, "right")
    assert peace.tracking_id != pointing.tracking_id


def test_rule_schema_accepts_only_three_hand_static_gestures():
    def definition(gesture):
        return RuleDefinition(rule_id="static", condition={"kind": "CONDITION", "operator": "GESTURE_IS",
            "entity_type": "hand", "value": gesture})
    for gesture in ("PEACE_SIGN", "POINTING", "OPEN_PALM"):
        rule = definition(gesture)
        assert rule.condition.value == gesture
        assert validate_rule(rule) == rule
    for gesture in ("CLOSED_FIST", "PINCH", "wave"):
        with pytest.raises(ValidationError):
            definition(gesture)


@pytest.mark.parametrize("status,expected", [("MATCH", True), ("NO_MATCH", False), ("UNKNOWN", False)])
def test_hand_gesture_rule_matches_only_explicit_match(status, expected):
    definition = RuleDefinition(rule_id="peace", condition={"kind": "CONDITION", "operator": "GESTURE_IS",
        "entity_type": "hand", "value": "PEACE_SIGN"})
    rule = compile_rule(definition)
    entity = Entity(entity_id="h1", entity_type=EntityType.HAND, tracking_id="t1")
    observation = Observation(entity_id="h1", timestamp=0, source="synthetic",
        attributes={"static_gestures": {"PEACE_SIGN": {"status": status}}})
    scene = SceneState(frame_id="f0", timestamp=0, entities=(entity,), observations=(observation,))
    assert RuleEvaluator().evaluate(rule, scene)[0].matched is expected


class _FakeHands:
    name = "synthetic_hands"

    def initialize(self): pass
    def close(self): pass
    def get_capabilities(self):
        return DetectorCapabilities(entity_types=frozenset({EntityType.HAND}), landmarks=True,
            features=frozenset({"hands.entities", "hands.landmarks", "hands.handedness"}))
    def process_frame(self, frame):
        detections = []
        for index, (label, pose) in enumerate((
            ("left", "peace"), ("right", "pointing")), 1):
            landmarks = tuple(Landmark(name=name, x=x, y=y) for name, x, y in (
                ("wrist", .5, .8), ("thumb_cmc", .45, .7), ("thumb_mcp", .4, .65),
                ("thumb_ip", .35, .6), ("thumb_tip", .3, .55),
                ("index_mcp", .4, .6), ("index_pip", .4, .5), ("index_dip", .4, .4), ("index_tip", .4, .3),
                ("middle_mcp", .5, .6), ("middle_pip", .5, .5), ("middle_dip", .5, .4), ("middle_tip", .5, .3),
                ("ring_mcp", .6, .6), ("ring_pip", .6, .5), ("ring_dip", .6, .4), ("ring_tip", .6, .3),
                ("pinky_mcp", .7, .6), ("pinky_pip", .7, .5), ("pinky_dip", .7, .4), ("pinky_tip", .7, .3),
            ))
            detections.append(Detection(EntityType.HAND, label, None, None, landmarks,
                {"handedness": label, "coordinate_space": "normalized_image"}, self.name,
                landmark_topology="hand_21", tracking_id=f"track-{index}", tracking_policy="native"))
        return DetectionBatch(tuple(detections))


def test_scene_integration_keeps_two_hands_independent_and_stream_scoped():
    import numpy as np
    manager = PerceptionManager()
    manager.enable_hand_gesture_recognition()
    manager._hand_feature_recognizer = _FakeFingerRecognizer()
    backend = _FakeHands()
    manager.register(backend)
    manager.enable(backend.name)
    scene = manager.process_frame(Frame(np.zeros((480, 640, 3), dtype=np.uint8), "f0", 0,
                                        stream_id="camera-1"))
    records = {item.entity_id: item for item in scene.observations}
    results = [item.attributes["static_gestures"] for item in records.values()]
    assert results[0]["PEACE_SIGN"]["status"] == "MATCH"
    assert results[1]["POINTING"]["status"] == "MATCH"
    assert results[0]["PEACE_SIGN"]["stream_id"] == "camera-1"
    assert results[1]["PEACE_SIGN"]["hand_id"] != results[0]["PEACE_SIGN"]["hand_id"]
    assert "hands.static_gestures" in CapabilityRegistry.from_perception_manager(manager).names()
    output = io.StringIO()
    logger = HandGestureRecognitionJSONL(output)
    logger.record_scene(1, scene)
    logged = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(logged) == 2
    assert {item["tracking_id"] for item in logged} == {"track-1", "track-2"}
    assert all(item["stream_id"] == "camera-1" for item in logged)


class _FakeFingerRecognizer:
    def recognize(self, entity, observation, **kwargs):
        peace = entity.tracking_id == "track-1"
        values = (states(index="EXTENDED", middle="EXTENDED", ring="FOLDED", pinky="FOLDED")
                  if peace else
                  states(index="EXTENDED", middle="FOLDED", ring="FOLDED", pinky="FOLDED"))
        return feature_result(values, hand_id=entity.entity_id, tracking_id=entity.tracking_id,
                              handedness="left" if peace else "right")


@pytest.mark.parametrize("instruction,gesture", [
    ("Recognize a peace sign", "PEACE_SIGN"),
    ("Detect a pointing hand", "POINTING"),
    ("Detect an open palm", "OPEN_PALM"),
])
def test_language_compiler_requires_capability_and_accepts_only_supported_label(instruction, gesture):
    registry = CapabilityRegistry.builtin_mediapipe()
    no_cap = InstructionParser(MockLLMProvider([]), registry).parse(instruction)
    assert no_cap.disposition == "unsupported"
    registry.register("hands.static_gestures", PerceptionModule.HANDS, "deterministic static hand gestures")
    payload = {"disposition": "ready", "rule": {"rule_id": "peace", "condition": {
        "kind": "CONDITION", "operator": "GESTURE_IS", "entity_type": "hand", "value": gesture}}}
    parser = InstructionParser(MockLLMProvider([json.dumps(payload)]), registry)
    result = parser.parse(instruction)
    assert result.disposition == "ready"
    assert result.compiled


@pytest.mark.parametrize("instruction", ["Detect a closed fist", "Detect a pinch", "Recognize a thumbs up"])
def test_closed_fist_pinch_and_other_unimplemented_hand_signals_stay_unsupported(instruction):
    registry = CapabilityRegistry.builtin_mediapipe()
    registry.register("hands.static_gestures", PerceptionModule.HANDS, "static patterns")
    result = InstructionParser(_EmptyProvider(), registry).parse(instruction)
    assert result.disposition == "unsupported"
    assert result.preflight_error


class _EmptyProvider:
    def generate_json(self, **kwargs):
        raise AssertionError("unsupported instructions must be rejected before provider calls")

    def check_connection(self):
        return True

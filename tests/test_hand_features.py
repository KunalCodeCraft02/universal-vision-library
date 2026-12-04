from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.models import PerceptionModule
from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.recognition.hand_features import (
    HAND_21_ORDER, FingerName, FingerState, HandFeatureRecognizer,
    HandFeatureRecognizerConfig,
)
from universal_vision.rules.evaluator import RuleEvaluator
from universal_vision.rules.compiler import compile_rule
from universal_vision.rules.schema import RuleDefinition
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Landmark, Observation
from universal_vision.scene.scene_state import SceneState


def _points(states=None, *, scale=1.0, rotation=0.0, handedness="left", confidence=None,
            image_size=(640, 640)):
    states = states or {finger: "extended" for finger in FingerName}
    raw = {
        "wrist": (.50, .82),
        "thumb_cmc": (.42, .64), "thumb_mcp": (.34, .60),
        "thumb_ip": (.26, .56), "thumb_tip": (.18, .52),
    }
    for index, finger in enumerate((FingerName.INDEX, FingerName.MIDDLE, FingerName.RING, FingerName.PINKY)):
        x = .36 + index * .09
        if states.get(finger) == "extended":
            chain = ((x, .62), (x, .46), (x, .30), (x, .14))
        elif states.get(finger) == "folded":
            chain = ((x, .62), (x, .46), (x, .51), (x, .60))
        else:
            chain = ((x, .62), (x, .46), (x + .04, .40), (x + .07, .40))
        for name, point in zip((f"{finger.value}_mcp", f"{finger.value}_pip",
                                f"{finger.value}_dip", f"{finger.value}_tip"), chain):
            raw[name] = point
    if states.get(FingerName.THUMB) == "folded":
        raw.update({"thumb_cmc": (.42, .64), "thumb_mcp": (.38, .62),
                    "thumb_ip": (.40, .66), "thumb_tip": (.43, .70)})
    theta = math.radians(rotation)
    cx, cy = .5, .5
    transformed = {}
    for name, (x, y) in raw.items():
        x, y = cx + (x - cx) * scale, cy + (y - cy) * scale
        rotated_x = cx + (x - cx) * math.cos(theta) - (y - cy) * math.sin(theta)
        rotated_y = cy + (x - cx) * math.sin(theta) + (y - cy) * math.cos(theta)
        transformed[name] = (cx + (rotated_x - cx) * 640 / image_size[0],
                             cy + (rotated_y - cy) * 640 / image_size[1])
    landmarks = tuple(Landmark(name=name, x=transformed[name][0], y=transformed[name][1],
                              confidence=confidence) for name in HAND_21_ORDER)
    return landmarks


def _recognize(states=None, **kwargs):
    include_diagnostics = kwargs.pop("include_diagnostics", False)
    image_size = kwargs.pop("image_size", (640, 640))
    entity = Entity(entity_id=kwargs.pop("entity_id", "hand-1"), entity_type=EntityType.HAND,
                    tracking_id=kwargs.pop("tracking_id", "provider:stream:1"), label="hand")
    attrs = {"coordinate_space": kwargs.pop("coordinate_space", "normalized_image"),
             "handedness": kwargs.pop("handedness", "left")}
    landmarks = kwargs.pop("landmarks", None)
    topology = kwargs.pop("topology", "hand_21")
    if landmarks is None:
        point_size = image_size if isinstance(image_size, tuple) and all(
            isinstance(value, int) and value > 0 for value in image_size) else (640, 640)
        landmarks = _points(states, image_size=point_size, **kwargs)
    observation = Observation.model_construct(entity_id=entity.entity_id, timestamp=1.0,
                                              confidence=None, source="fake-provider", attributes=attrs,
                                              landmarks=landmarks, landmark_topology=topology)
    return HandFeatureRecognizer().recognize(entity, observation, image_size=image_size,
                                             include_diagnostics=include_diagnostics)


@pytest.mark.parametrize("states", [
    {finger: "extended" for finger in FingerName},
    {finger: "folded" for finger in FingerName},
    {FingerName.THUMB: "extended", FingerName.INDEX: "extended", FingerName.MIDDLE: "folded",
     FingerName.RING: "folded", FingerName.PINKY: "folded"},
    {FingerName.THUMB: "folded", FingerName.INDEX: "folded", FingerName.MIDDLE: "extended",
     FingerName.RING: "folded", FingerName.PINKY: "folded"},
    {FingerName.THUMB: "folded", FingerName.INDEX: "folded", FingerName.MIDDLE: "folded",
     FingerName.RING: "extended", FingerName.PINKY: "folded"},
    {FingerName.THUMB: "folded", FingerName.INDEX: "folded", FingerName.MIDDLE: "folded",
     FingerName.RING: "folded", FingerName.PINKY: "extended"},
    {FingerName.THUMB: "extended", FingerName.INDEX: "folded", FingerName.MIDDLE: "folded",
     FingerName.RING: "folded", FingerName.PINKY: "folded"},
    {FingerName.THUMB: "folded", FingerName.INDEX: "extended", FingerName.MIDDLE: "extended",
     FingerName.RING: "extended", FingerName.PINKY: "extended"},
])
def test_all_finger_state_combinations(states):
    result = _recognize(states)
    assert result.supported_topology
    for finger, expected in states.items():
        assert result.finger_states[finger] == FingerState(expected.upper())


@pytest.mark.parametrize("missing", ["thumb_tip", "index_tip", "middle_pip"])
def test_missing_landmarks_are_unknown_and_reported(missing):
    landmarks = tuple(item for item in _points() if item.name != missing)
    result = _recognize(landmarks=landmarks)
    finger = missing.split("_")[0]
    assert result.finger_states[FingerName(finger)] == FingerState.UNKNOWN
    assert missing in result.missing_landmarks


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_landmarks_are_invalid_not_fabricated(bad):
    landmarks = list(_points())
    index = next(i for i, item in enumerate(landmarks) if item.name == "index_pip")
    landmarks[index] = Landmark.model_construct(name="index_pip", x=bad, y=.4, z=None, confidence=None)
    result = _recognize(landmarks=tuple(landmarks))
    assert result.finger_states[FingerName.INDEX] == FingerState.UNKNOWN
    assert "index_pip" in result.invalid_landmarks


def test_degenerate_joint_and_invalid_topology_return_unknown():
    landmarks = list(_points())
    indexes = {item.name: i for i, item in enumerate(landmarks)}
    landmarks[indexes["index_mcp"]] = landmarks[indexes["index_mcp"]].model_copy(
        update={"x": landmarks[indexes["index_pip"]].x, "y": landmarks[indexes["index_pip"]].y})
    degenerate = _recognize(landmarks=tuple(landmarks))
    assert degenerate.finger_states[FingerName.INDEX] == FingerState.UNKNOWN
    unsupported = _recognize(topology="wholebody_133")
    assert not unsupported.supported_topology
    assert set(unsupported.finger_states.values()) == {FingerState.UNKNOWN}


def test_scale_and_in_plane_rotation_do_not_change_classification():
    baseline = _recognize()
    for scale, rotation in ((.75, 35), (1.0, -40), (1.2, 0)):
        result = _recognize(scale=scale, rotation=rotation)
        assert result.finger_states == baseline.finger_states


@pytest.mark.parametrize("image_size", [(640, 640), (1920, 1080), (1080, 1920), (4032, 3024)])
def test_aspect_corrected_geometry_is_invariant_for_equivalent_image_poses(image_size):
    for pose in (
        {finger: "extended" for finger in FingerName},
        {finger: "folded" for finger in FingerName},
        {FingerName.THUMB: "extended", FingerName.INDEX: "extended",
         FingerName.MIDDLE: "folded", FingerName.RING: "folded", FingerName.PINKY: "folded"},
    ):
        baseline = _recognize(pose, image_size=(640, 640))
        scaled = _recognize(pose, image_size=image_size)
        assert scaled.finger_states == baseline.finger_states
        assert scaled.joint_angles == pytest.approx(baseline.joint_angles)
        assert scaled.diagnostics is None


@pytest.mark.parametrize("image_size", [(1920, 1080), (1080, 1920)])
def test_aspect_corrected_rotated_and_scaled_poses_keep_angles_and_ratios(image_size):
    baseline = _recognize(rotation=37, scale=.8, image_size=(640, 640), include_diagnostics=True)
    transformed = _recognize(rotation=37, scale=.8, image_size=image_size,
                             include_diagnostics=True)
    assert transformed.finger_states == baseline.finger_states
    assert transformed.joint_angles == pytest.approx(baseline.joint_angles)
    assert transformed.geometry_coordinate_space == "pixel_xy_local_wrist"
    assert transformed.image_dimensions == image_size
    assert transformed.diagnostics["index"]["palm_relative_ratios"]["tip_chord_to_chain"] == pytest.approx(
        baseline.diagnostics["index"]["palm_relative_ratios"]["tip_chord_to_chain"])


@pytest.mark.parametrize("image_size", [(640, 640), (1920, 1080), (1080, 1920)])
@pytest.mark.parametrize("handedness", ["left", "right"])
def test_thumb_pose_is_rotation_and_handedness_independent(image_size, handedness):
    pose = {finger: "folded" for finger in FingerName}
    pose[FingerName.THUMB] = "extended"
    baseline = _recognize(pose, handedness=handedness, image_size=(640, 640), include_diagnostics=True)
    for rotation in (0, 90, 180, 270):
        result = _recognize(pose, handedness=handedness, rotation=rotation,
                            image_size=image_size, include_diagnostics=True)
        assert result.finger_states[FingerName.THUMB] == baseline.finger_states[FingerName.THUMB]
        assert result.diagnostics["thumb"]["joint_angles_degrees"] == pytest.approx(
            baseline.diagnostics["thumb"]["joint_angles_degrees"])
        assert "thumb_tip:index_tip" in result.diagnostics["thumb"]["segment_lengths_image_pixels"]


def test_thumb_obscuration_stays_unknown_after_aspect_correction():
    landmarks = tuple(item for item in _points(image_size=(1920, 1080)) if item.name != "thumb_tip")
    result = _recognize(landmarks=landmarks, image_size=(1920, 1080), include_diagnostics=True)
    assert result.finger_states[FingerName.THUMB] == FingerState.UNKNOWN
    assert "MISSING_LANDMARK" in result.diagnostics["thumb"]["unknown_reasons"]


@pytest.mark.parametrize("image_size", [None, (0, 480), (640, -1), (640.0, 480), [640, 480]])
def test_missing_or_invalid_image_dimensions_never_classify_confidently(image_size):
    result = _recognize(image_size=image_size, include_diagnostics=True)
    assert set(result.finger_states.values()) == {FingerState.UNKNOWN}
    assert set(result.geometry_quality.values()) == {"unsupported_image_dimensions"}
    assert all("UNSUPPORTED_IMAGE_DIMENSIONS" in item["unknown_reasons"]
               for item in result.diagnostics.values())


def test_optional_geometry_diagnostics_preserve_classification_and_landmark_values():
    plain = _recognize()
    detailed = _recognize(include_diagnostics=True)
    assert detailed.finger_states == plain.finger_states
    assert detailed.coordinate_space == "normalized_image"
    assert detailed.diagnostics["index"]["coordinate_space"] == "normalized_image"
    assert detailed.diagnostics["index"]["landmarks"]["index_pip"] == {
        "index": 6, "x": pytest.approx(.36), "y": pytest.approx(.46),
        "z": None, "confidence": None, "visibility": None, "presence": None, "valid": True,
    }
    assert detailed.diagnostics["index"]["unknown_reasons"] == []
    assert detailed.per_landmark_confidence_available is False


def test_optional_diagnostics_report_missing_and_degenerate_geometry_reasons():
    missing = _recognize(landmarks=tuple(item for item in _points() if item.name != "index_tip"),
                         include_diagnostics=True)
    assert "MISSING_LANDMARK" in missing.diagnostics["index"]["unknown_reasons"]
    landmarks = list(_points())
    indexes = {item.name: i for i, item in enumerate(landmarks)}
    landmarks[indexes["index_mcp"]] = landmarks[indexes["index_mcp"]].model_copy(
        update={"x": landmarks[indexes["index_pip"]].x, "y": landmarks[indexes["index_pip"]].y})
    degenerate = _recognize(landmarks=tuple(landmarks), include_diagnostics=True)
    assert "DEGENERATE_VECTOR" in degenerate.diagnostics["index"]["unknown_reasons"]


def test_optional_diagnostics_identify_low_confidence_without_fabricating_other_fields():
    result = _recognize(confidence=.1, include_diagnostics=True)
    assert result.finger_states[FingerName.INDEX] == FingerState.UNKNOWN
    diagnostic = result.diagnostics["index"]
    assert "LOW_CONFIDENCE" in diagnostic["unknown_reasons"]
    assert diagnostic["landmarks"]["index_pip"]["confidence"] == .1
    assert diagnostic["landmarks"]["index_pip"]["visibility"] is None
    assert diagnostic["landmarks"]["index_pip"]["presence"] is None


def test_optional_diagnostics_preserve_supplied_z_visibility_and_presence():
    landmarks = list(_points())
    index = next(i for i, item in enumerate(landmarks) if item.name == "index_pip")
    landmarks[index] = landmarks[index].model_copy(update={"z": -.04, "visibility": .71, "presence": .83})
    result = _recognize(landmarks=tuple(landmarks), include_diagnostics=True)
    point = result.diagnostics["index"]["landmarks"]["index_pip"]
    assert point["z"] == -.04
    assert point["visibility"] == .71
    assert point["presence"] == .83
    assert point["confidence"] is None


def test_optional_diagnostics_keep_hands_and_tracking_ids_independent():
    left = _recognize(entity_id="left-hand", tracking_id="left:1", include_diagnostics=True)
    right = _recognize({finger: "folded" for finger in FingerName}, entity_id="right-hand",
                       tracking_id="right:1", handedness="right", include_diagnostics=True)
    assert left.tracking_id == "left:1" and right.tracking_id == "right:1"
    assert left.entity_id != right.entity_id
    assert left.diagnostics != right.diagnostics


def test_low_confidence_handedness_and_tracking_are_preserved():
    low_confidence = _recognize(confidence=.1)
    assert set(low_confidence.finger_states.values()) == {FingerState.UNKNOWN}
    assert low_confidence.per_landmark_confidence_available
    left = _recognize(handedness="left", tracking_id=None)
    right = _recognize(handedness="right", tracking_id="right-stream:2")
    unknown = _recognize(handedness="unknown")
    assert left.handedness == "left" and left.tracking_id is None
    assert right.handedness == "right" and right.tracking_id == "right-stream:2"
    assert unknown.handedness is None


def test_two_hand_results_remain_independent():
    left = _recognize({finger: "extended" for finger in FingerName}, entity_id="left-hand",
                      tracking_id="cam:left:1")
    right = _recognize({finger: "folded" for finger in FingerName}, entity_id="right-hand",
                       handedness="right", tracking_id="cam:right:1")
    assert left.entity_id != right.entity_id
    assert left.tracking_id != right.tracking_id
    assert left.finger_states != right.finger_states


class HandBackend:
    name = "fake_hands"

    def __init__(self, landmarks):
        self.landmarks = landmarks

    def initialize(self):
        pass

    def close(self):
        pass

    def get_capabilities(self):
        return DetectorCapabilities(entity_types=frozenset({EntityType.HAND}), landmarks=True,
                                    features=frozenset({"hands.entities", "hands.landmarks"}))

    def detect(self, frame):
        return self.process_frame(frame)

    def process_frame(self, frame):
        return DetectionBatch((Detection(EntityType.HAND, "left", None, landmarks=self.landmarks,
                                         attributes={"handedness": "left", "coordinate_space": "normalized_image"},
                                         source=self.name, landmark_topology="hand_21",
                                         tracking_id="fake:stream:1", tracking_policy="native"),))


def _rule(state):
    return RuleDefinition.model_validate({"rule_id": "finger", "condition": {
        "kind": "CONDITION", "operator": "FINGER_STATE_IS", "entity_type": "hand",
        "attribute": "index", "value": state,
    }})


@pytest.mark.parametrize("finger_state,expected", [("extended", True), ("folded", False)])
def test_finger_state_rule_uses_recognized_scene_features(finger_state, expected):
    states = {finger: "folded" for finger in FingerName}
    states[FingerName.INDEX] = finger_state
    manager = PerceptionManager(hand_feature_recognizer=HandFeatureRecognizer())
    manager.register(HandBackend(_points(states)))
    registry = CapabilityRegistry.from_perception_manager(manager, enabled_only=False)
    assert registry.has("hands.finger_states")
    manager.enable("fake_hands")
    frame = Frame(np.zeros((640, 640, 3), dtype=np.uint8), "f0", 1.0, stream_id="stream")
    scene = manager.process_frame(frame)
    result = RuleEvaluator().evaluate(compile_rule(_rule("EXTENDED")), scene)
    assert result[0].matched is expected
    manager.close()


def test_unknown_and_missing_scene_feature_do_not_match_rule():
    manager = PerceptionManager(hand_feature_recognizer=HandFeatureRecognizer())
    manager.register(HandBackend(_points()))
    manager.enable("fake_hands")
    frame = Frame(np.zeros((640, 640, 3), dtype=np.uint8), "f0", 1.0, stream_id="stream")
    scene = manager.process_frame(frame)
    obs = scene.observations[0].model_copy(update={"attributes": {"coordinate_space": "normalized_image"}})
    missing = scene.model_copy(update={"observations": (obs,)})
    result = RuleEvaluator().evaluate(compile_rule(_rule("EXTENDED")), missing)
    assert result[0].matched is False
    manager.close()


@pytest.mark.parametrize("finger_state,requested,expected", [
    ("extended", "EXTENDED", True), ("folded", "FOLDED", True),
    ("folded", "EXTENDED", False),
])
def test_rules_match_only_requested_known_state(finger_state, requested, expected):
    states = {finger: "folded" for finger in FingerName}
    states[FingerName.INDEX] = finger_state
    manager = PerceptionManager(hand_feature_recognizer=HandFeatureRecognizer())
    manager.register(HandBackend(_points(states)))
    manager.enable("fake_hands")
    scene = manager.process_frame(Frame(np.zeros((640, 640, 3), dtype=np.uint8), "f0", 1.0,
                                        stream_id="stream"))
    result = RuleEvaluator().evaluate(compile_rule(_rule(requested)), scene)
    assert result[0].matched is expected
    manager.close()


def test_invalid_coordinate_space_and_unavailable_detection_are_safe():
    result = _recognize(coordinate_space="world_meters")
    assert set(result.finger_states.values()) == {FingerState.UNKNOWN}
    assert "coordinate_space:'world_meters'" in result.invalid_landmarks

    class EmptyHandBackend(HandBackend):
        def process_frame(self, frame):
            return DetectionBatch()

    manager = PerceptionManager(hand_feature_recognizer=HandFeatureRecognizer())
    manager.register(EmptyHandBackend(()))
    manager.enable("fake_hands")
    scene = manager.process_frame(Frame(np.zeros((32, 32, 3), dtype=np.uint8), "f0", 1.0,
                                        stream_id="stream"))
    assert scene.entities == () and scene.observations == ()
    manager.close()


def test_recognizer_config_rejects_ambiguous_threshold_order():
    with pytest.raises(ValueError, match="below"):
        HandFeatureRecognizerConfig(extended_joint_angle_degrees=120, folded_joint_angle_degrees=125)


def test_both_fingers_condition_is_composable_and_unknown_is_not_rule_value():
    definition = RuleDefinition.model_validate({"rule_id": "two-fingers", "condition": {
        "kind": "ALL", "children": [
            {"kind": "CONDITION", "operator": "FINGER_STATE_IS", "entity_type": "hand",
             "attribute": "index", "value": "EXTENDED"},
            {"kind": "CONDITION", "operator": "FINGER_STATE_IS", "entity_type": "hand",
             "attribute": "middle", "value": "EXTENDED"},
        ],
    }})
    assert compile_rule(definition).rule_id == "two-fingers"
    with pytest.raises(ValueError, match="EXTENDED or FOLDED"):
        _rule("UNKNOWN")


def test_ordinary_package_import_does_not_load_native_vision_frameworks():
    code = ("import sys, universal_vision; "
            "assert not {'mediapipe','torch','ultralytics'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_recognition_capability_requires_activation_and_landmark_provider():
    assert not PerceptionManager().hand_feature_recognition_available
    manager = PerceptionManager(hand_feature_recognizer=HandFeatureRecognizer())
    assert not CapabilityRegistry.from_perception_manager(manager, enabled_only=False).has("hands.finger_states")
    manager.register(HandBackend(_points()))
    assert manager.hand_feature_recognition_available

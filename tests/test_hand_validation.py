from __future__ import annotations

from io import StringIO
import json

from universal_vision.recognition.hand_validation import HandRecognitionJSONL
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Observation
from universal_vision.scene.scene_state import SceneState


def _scene(frame_number, states, *, tracking_id="cam:1", attrs=None):
    entity = Entity(entity_id=f"hand-{frame_number}", entity_type=EntityType.HAND,
                    tracking_id=tracking_id, label="left")
    attributes = {"handedness": "left", "finger_states": states}
    attributes.update(attrs or {})
    observation = Observation(entity_id=entity.entity_id, timestamp=frame_number / 30,
                              source="test-hand-backend", attributes=attributes)
    return SceneState(frame_id=f"frame-{frame_number}", timestamp=frame_number / 30,
                      entities=(entity,), observations=(observation,))


def test_jsonl_records_frame_time_hand_and_all_five_actual_states():
    output = StringIO()
    logger = HandRecognitionJSONL(output)
    actual = {"thumb": "UNKNOWN", "index": "EXTENDED", "middle": "FOLDED",
              "ring": "UNKNOWN", "pinky": "EXTENDED"}
    logger.record_scene(3, _scene(3, actual))
    record = json.loads(output.getvalue())
    assert record == {
        "frame_number": 3,
        "timestamp": .1,
        "hand_id": "cam:1",
        "entity_id": "hand-3",
        "tracking_id": "cam:1",
        "handedness": "left",
        "finger_states": actual,
    }


def test_summary_counts_extended_folded_and_unknown_per_finger():
    logger = HandRecognitionJSONL(StringIO())
    logger.record_scene(1, _scene(1, {"thumb": "UNKNOWN", "index": "EXTENDED",
                                     "middle": "FOLDED", "ring": "UNKNOWN", "pinky": "EXTENDED"}))
    logger.record_scene(2, _scene(2, {"thumb": "FOLDED", "index": "EXTENDED",
                                     "middle": "UNKNOWN", "ring": "FOLDED", "pinky": "UNKNOWN"}))
    summary = logger.summary()
    assert summary["total_frames"] == 2
    assert summary["hand_observations"] == 2
    assert summary["finger_state_distribution"]["thumb"] == {
        "EXTENDED": 0, "FOLDED": 1, "UNKNOWN": 1,
    }
    assert summary["finger_state_distribution"]["index"] == {
        "EXTENDED": 2, "FOLDED": 0, "UNKNOWN": 0,
    }


def test_invalid_or_absent_state_stays_unknown_and_missing_recognition_is_not_logged():
    output = StringIO()
    logger = HandRecognitionJSONL(output)
    logger.record_scene(1, _scene(1, {"index": "EXTENDED", "middle": "NOT_A_STATE"}))
    logger.record_scene(2, _scene(2, {}, attrs={"finger_states": None}))
    record = json.loads(output.getvalue())
    assert record["finger_states"]["index"] == "EXTENDED"
    assert record["finger_states"]["middle"] == "UNKNOWN"
    assert record["finger_states"]["thumb"] == "UNKNOWN"
    assert logger.summary()["hand_observations"] == 1


def test_optional_diagnostics_jsonl_is_valid_and_keeps_frame_and_tracking_metadata():
    recognition = {
        "supported_topology": True,
        "missing_landmarks": [],
        "invalid_landmarks": [],
        "per_landmark_confidence_available": False,
        "diagnostics": {"index": {"state": "UNKNOWN", "unknown_reasons": ["AMBIGUOUS_GEOMETRY"]}},
    }
    output, diagnostics = StringIO(), StringIO()
    logger = HandRecognitionJSONL(output, diagnostics)
    logger.record_scene(7, _scene(7, {"index": "UNKNOWN"},
                                  attrs={"coordinate_space": "normalized_image",
                                         "finger_recognition": recognition}))
    record = json.loads(diagnostics.getvalue())
    assert record["frame_number"] == 7
    assert record["tracking_id"] == "cam:1"
    assert record["coordinate_space"] == "normalized_image"
    assert record["landmark_validity"]["per_landmark_confidence_available"] is False
    assert record["fingers"]["index"]["unknown_reasons"] == ["AMBIGUOUS_GEOMETRY"]

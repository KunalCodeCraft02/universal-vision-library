"""JSONL logging and state-count summaries for hand-recognition validation."""

from __future__ import annotations

from collections import Counter
import json
from threading import Lock
from typing import TextIO

from universal_vision.scene.entities import EntityType
from universal_vision.scene.scene_state import SceneState


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
STATES = ("EXTENDED", "FOLDED", "UNKNOWN")


class HandRecognitionJSONL:
    """Write actual recognized hand states and accumulate deterministic counts."""

    def __init__(self, output: TextIO, diagnostics_output: TextIO | None = None) -> None:
        self._output = output
        self._diagnostics_output = diagnostics_output
        self.frame_count = 0
        self.hand_observations = 0
        self._counts = {finger: Counter({state: 0 for state in STATES}) for finger in FINGERS}

    def record_scene(self, frame_number: int, scene: SceneState) -> None:
        self.frame_count = max(self.frame_count, frame_number)
        entities = {entity.entity_id: entity for entity in scene.entities}
        for observation in scene.observations:
            entity = entities.get(observation.entity_id)
            if entity is None or entity.entity_type != EntityType.HAND:
                continue
            result = observation.attributes.get("finger_states")
            if not isinstance(result, dict):
                # No recognizer result means no recognition record; do not invent one.
                continue
            states = {
                finger: _valid_state(result.get(finger))
                for finger in FINGERS
            }
            record = {
                "frame_number": frame_number,
                "timestamp": scene.timestamp,
                "hand_id": entity.tracking_id or entity.entity_id,
                "entity_id": entity.entity_id,
                "tracking_id": entity.tracking_id,
                "handedness": observation.attributes.get("handedness") or "UNKNOWN",
                "finger_states": states,
            }
            self._output.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            if self._diagnostics_output is not None:
                detailed = observation.attributes.get("finger_recognition")
                if isinstance(detailed, dict):
                    diagnostic_record = {
                        "frame_number": frame_number,
                        "timestamp": scene.timestamp,
                        "hand_id": entity.tracking_id or entity.entity_id,
                        "entity_id": entity.entity_id,
                        "tracking_id": entity.tracking_id,
                        "handedness": observation.attributes.get("handedness"),
                        "topology_id": observation.landmark_topology,
                        "coordinate_space": observation.attributes.get("coordinate_space"),
                        "supported_topology": detailed.get("supported_topology"),
                        "image_dimensions": detailed.get("image_dimensions"),
                        "geometry_coordinate_space": detailed.get("geometry_coordinate_space"),
                        "landmark_validity": {
                            "missing": detailed.get("missing_landmarks", []),
                            "invalid": detailed.get("invalid_landmarks", []),
                            "per_landmark_confidence_available": detailed.get(
                                "per_landmark_confidence_available", False),
                        },
                        "finger_states": states,
                        "fingers": detailed.get("diagnostics", {}),
                    }
                    self._diagnostics_output.write(
                        json.dumps(diagnostic_record, separators=(",", ":"), allow_nan=False) + "\n")
            self.hand_observations += 1
            for finger, state in states.items():
                self._counts[finger][state] += 1

    def summary(self) -> dict:
        return {
            "total_frames": self.frame_count,
            "hand_observations": self.hand_observations,
            "finger_state_distribution": {
                finger: {state: self._counts[finger][state] for state in STATES}
                for finger in FINGERS
            },
        }


class HandGestureRecognitionJSONL:
    """Write per-frame static gesture decisions without changing finger logs."""

    def __init__(self, output: TextIO) -> None:
        self._output = output

    def record_scene(self, frame_number: int, scene: SceneState) -> None:
        entities = {entity.entity_id: entity for entity in scene.entities}
        for observation in scene.observations:
            entity = entities.get(observation.entity_id)
            results = observation.attributes.get("static_gestures")
            if entity is None or entity.entity_type != EntityType.HAND or not isinstance(results, dict):
                continue
            matches = [name for name, result in results.items()
                       if isinstance(result, dict) and result.get("status") == "MATCH"]
            status = ("MATCH" if matches else
                      "UNKNOWN" if any(isinstance(result, dict) and result.get("status") == "UNKNOWN"
                                       for result in results.values()) else "NO_MATCH")
            record = {
                "frame_number": frame_number,
                "timestamp": scene.timestamp,
                "hand_id": entity.tracking_id or entity.entity_id,
                "entity_id": entity.entity_id,
                "tracking_id": entity.tracking_id,
                "stream_id": next((item.get("stream_id") for item in results.values()
                                    if isinstance(item, dict)), None),
                "handedness": observation.attributes.get("handedness"),
                "finger_states": observation.attributes.get("finger_states", {}),
                "gesture": matches[0] if len(matches) == 1 else None,
                "status": status,
                "results": results,
            }
            self._output.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


class TemporalHandGestureJSONL:
    """Write per-frame temporal snapshots and the events attached to each hand."""

    def __init__(self, output: TextIO) -> None:
        self._output = output
        self._lock = Lock()

    def record_scene(self, frame_number: int, scene: SceneState) -> None:
        entities = {entity.entity_id: entity for entity in scene.entities}
        for observation in scene.observations:
            entity = entities.get(observation.entity_id)
            result = observation.attributes.get("temporal_gesture_recognition")
            if entity is None or entity.entity_type != EntityType.HAND or not isinstance(result, dict):
                continue
            record = {
                "record_type": "snapshot",
                "frame_number": frame_number,
                "timestamp": scene.timestamp,
                "hand_id": entity.entity_id,
                "tracking_id": entity.tracking_id,
                "stream_id": result.get("stream_id"),
                "result": result,
            }
            with self._lock:
                self._output.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")

    def record_event(self, event) -> None:
        record = {"record_type": "event", "event": event.model_dump(mode="json")}
        with self._lock:
            self._output.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def _valid_state(value: object) -> str:
    return value if isinstance(value, str) and value in STATES else "UNKNOWN"

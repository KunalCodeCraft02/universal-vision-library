"""Run a bounded live hand-detection preview from a local webcam.

Example:
    python examples/webcam_quick_start.py --camera 0
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import universal_vision as uv


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL = _PROJECT_ROOT / "models" / "hand_landmarker.task"
_MAX_DURATION_SECONDS = 30.0


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="non-negative camera index (default: 0)")
    parser.add_argument("--model", type=Path, default=_DEFAULT_MODEL,
                        help="existing local Hand Landmarker model")
    parser.add_argument("--duration", type=float, default=_MAX_DURATION_SECONDS,
                        help="maximum run time in seconds (default: 30)")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("--camera must be a non-negative integer")
    if not math.isfinite(args.duration) or not 0 < args.duration <= _MAX_DURATION_SECONDS:
        parser.error(f"--duration must be greater than 0 and at most {_MAX_DURATION_SECONDS:g} seconds")
    if not args.model.is_file():
        parser.error(f"Hand Landmarker model does not exist: {args.model}")
    args.model = args.model.resolve()
    return args


def _configuration(camera_index: int, model_path: Path) -> dict[str, Any]:
    return {
        "rule": {
            "rule_id": "webcam_hand_presence",
            "event_name": "hand_detected",
            "condition": {
                "kind": "CONDITION",
                "operator": "ENTITY_PRESENT",
                "entity_type": "hand",
            },
        },
        "input_kind": "camera",
        "camera_index": camera_index,
        "provider_backends": [{
            "provider": "mediapipe",
            "backend": "hands",
            "model_path": model_path,
        }],
    }


def _scene_callback(scene: uv.SceneState, stats: dict[str, Any]) -> None:
    now = time.monotonic()
    stats["frames"] += 1
    stats["first_timestamp"] = scene.timestamp if stats["first_timestamp"] is None else stats["first_timestamp"]
    stats["last_timestamp"] = scene.timestamp

    entities = {entity.entity_id: entity for entity in scene.entities}
    hands = [
        (entities[observation.entity_id], observation)
        for observation in scene.observations
        if observation.entity_id in entities
        and entities[observation.entity_id].entity_type.value == "hand"
    ]
    if hands:
        stats["frames_with_hands"] += 1
        stats["hand_observations"] += len(hands)
        for entity, observation in hands:
            dimensions = observation.attributes.get("image_dimensions")
            if isinstance(dimensions, (list, tuple)) and len(dimensions) == 2:
                stats["dimensions"].add((int(dimensions[0]), int(dimensions[1])))
            stats["landmark_counts"].add(len(observation.landmarks))
            if observation.landmark_topology:
                stats["landmark_topologies"].add(observation.landmark_topology)
            if stats["first_detection"] is None:
                stats["first_detection"] = {
                    "timestamp": scene.timestamp,
                    "entity_id": entity.entity_id,
                    "tracking_id": entity.tracking_id,
                    "landmark_count": len(observation.landmarks),
                    "landmark_topology": observation.landmark_topology,
                    "confidence": observation.confidence,
                    "handedness_confidence": observation.attributes.get("handedness_confidence"),
                    "bounding_box": (
                        observation.bounding_box.model_dump()
                        if observation.bounding_box is not None else None
                    ),
                }
    if hands:
        if now - stats["last_hand_report"] < 1.0:
            return
        stats["last_hand_report"] = now
        print(f"[{scene.timestamp:.3f}s] frame {stats['frames']}: "
              f"{len(hands)} hand(s), {len(scene.observations)} observation(s)")
    else:
        if now - stats["last_empty_report"] < 1.0:
            return
        stats["last_empty_report"] = now
        print("  No hand detected in this frame.")
        return

    for entity, observation in hands:
        confidence = ("not provided" if observation.confidence is None
                      else f"{observation.confidence:.3f}")
        handedness_confidence = observation.attributes.get("handedness_confidence")
        if isinstance(handedness_confidence, (int, float)):
            handedness_confidence = f"{handedness_confidence:.3f}"
        box = observation.bounding_box.model_dump() if observation.bounding_box is not None else None
        print(
            f"  id={entity.entity_id} tracking={entity.tracking_id or 'unavailable'} "
            f"handedness={observation.attributes.get('handedness', 'unknown')} "
            f"confidence={confidence} handedness_confidence={handedness_confidence or 'unavailable'} "
            f"landmarks={len(observation.landmarks)} topology={observation.landmark_topology or 'unknown'} "
            f"box={box}"
        )


def main() -> int:
    args = _arguments()
    try:
        vision = uv.create(config=_configuration(args.camera, args.model))
    except uv.VisionError as exc:
        print(f"Could not configure UVL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    stats: dict[str, Any] = {
        "frames": 0,
        "frames_with_hands": 0,
        "hand_observations": 0,
        "first_timestamp": None,
        "last_timestamp": None,
        "last_hand_report": 0.0,
        "last_empty_report": 0.0,
        "dimensions": set(),
        "landmark_counts": set(),
        "landmark_topologies": set(),
        "first_detection": None,
        "events": [],
    }

    def report_event(event) -> None:
        stats["events"].append(event)
        print(
            f"EVENT name={event.name} timestamp={event.timestamp:.3f} "
            f"entity_ids={list(event.entity_ids)} rule_id={event.data.get('rule_id')}"
        )

    vision.on("hand_detected", report_event)
    print(f"Starting camera {args.camera} with model {args.model}")
    print(f"Preview is bounded to {args.duration:g} seconds; press q to stop sooner.")
    print("Frames are processed in memory only; no webcam media is written to disk.")

    timer = threading.Timer(args.duration, vision.stop)
    timer.daemon = True
    timer.start()
    exit_code = 0
    try:
        processed = vision.preview(
            window_name="UVL Webcam Quick Start",
            show_hand_features=True,
            on_scene=lambda scene: _scene_callback(scene, stats),
        )
        print(f"Preview stopped after {processed} processed frame(s).")
    except KeyboardInterrupt:
        print("Interrupted by user; stopping the webcam session.")
        exit_code = 130
    except uv.VisionError as exc:
        print(f"Webcam session failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        timer.cancel()
        try:
            vision.stop()
        except uv.VisionError as exc:
            print(f"Cleanup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            exit_code = 1

    first_timestamp = stats["first_timestamp"]
    last_timestamp = stats["last_timestamp"]
    elapsed = (last_timestamp - first_timestamp
               if first_timestamp is not None and last_timestamp is not None else 0.0)
    fps = (stats["frames"] - 1) / elapsed if elapsed > 0 else 0.0
    print(
        f"Summary: frames={stats['frames']} frames_with_hands={stats['frames_with_hands']} "
        f"empty_frames={stats['frames'] - stats['frames_with_hands']} "
        f"hand_observations={stats['hand_observations']} events={len(stats['events'])} "
        f"effective_fps={fps:.2f} dimensions={sorted(stats['dimensions']) or 'not observed'}"
    )
    print(
        f"Landmarks: counts={sorted(stats['landmark_counts']) or 'not observed'} "
        f"topologies={sorted(stats['landmark_topologies']) or 'not observed'} "
        f"first_detection={stats['first_detection'] or 'not observed'}"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

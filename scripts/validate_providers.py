"""Run bounded local-provider inference through UVL's public session API."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time
from typing import Any

import universal_vision as uv


_MEDIAPIPE_BACKENDS = {
    "hands": ("hands", "hand"),
    "face": ("face", "face"),
    "pose": ("body", "body"),
    "objects": ("objects", "object"),
}
_ATTRIBUTE_KEYS = {
    "class",
    "class_id",
    "category_index",
    "coordinate_space",
    "device",
    "handedness",
    "handedness_confidence",
    "image_dimensions",
    "mean_landmark_presence",
    "mean_landmark_visibility",
    "model_name",
    "provider",
    "provider_version",
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("mediapipe", "ultralytics"), required=True)
    parser.add_argument("--task", choices=tuple(_MEDIAPIPE_BACKENDS), required=True)
    parser.add_argument("--model", type=Path, required=True, help="existing local model file; never downloaded")
    parser.add_argument("--video", type=Path, required=True, help="existing local video file")
    parser.add_argument("--max-frames", type=int, required=True, help="positive upper bound on processed frames")
    args = parser.parse_args()
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.provider == "ultralytics" and args.task != "objects":
        parser.error("Ultralytics supports only --task objects")
    if not args.model.is_file():
        parser.error(f"model file does not exist: {args.model}")
    if not args.video.is_file():
        parser.error(f"video file does not exist: {args.video}")
    return args


def _configuration(args: argparse.Namespace) -> dict[str, Any]:
    backend: dict[str, Any]
    if args.provider == "mediapipe":
        backend_name, entity_type = _MEDIAPIPE_BACKENDS[args.task]
        backend = {
            "provider": "mediapipe",
            "backend": backend_name,
            "model_path": args.model,
        }
    else:
        entity_type = "object"
        backend = {
            "provider": "ultralytics",
            "backend": "objects",
            "model_path": args.model,
            "device": "cpu",
        }
    return {
        "rule": {
            "rule_id": "provider_validation",
            "event_name": "provider_detection",
            "condition": {
                "kind": "CONDITION",
                "operator": "ENTITY_PRESENT",
                "entity_type": entity_type,
            },
        },
        "input_kind": "video",
        "input_path": args.video,
        "provider_backends": [backend],
    }


def _detection_summary(entity: Any, observation: Any) -> dict[str, Any]:
    return {
        "entity_type": entity.entity_type.value,
        "label": entity.label,
        "tracking_id": entity.tracking_id,
        "source": observation.source,
        "confidence": observation.confidence,
        "bounding_box": (
            observation.bounding_box.model_dump() if observation.bounding_box is not None else None
        ),
        "landmark_topology": observation.landmark_topology,
        "landmark_count": len(observation.landmarks),
        "landmarks_sample": [
            landmark.model_dump()
            for landmark in observation.landmarks[:3]
        ],
        "attributes": {
            key: observation.attributes[key]
            for key in sorted(_ATTRIBUTE_KEYS)
            if key in observation.attributes
        },
    }


def _exception_chain(error: BaseException) -> list[dict[str, str]]:
    chain = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append({"type": type(current).__name__, "message": str(current)})
        current = current.__cause__ or current.__context__
    return chain


def main() -> int:
    args = _arguments()
    result: dict[str, Any] = {
        "provider": args.provider,
        "task": args.task,
        "model": str(args.model),
        "video": str(args.video),
        "max_frames": args.max_frames,
        "device": "cpu",
        "status": "FAIL",
        "frames_processed": 0,
        "frames_with_detections": 0,
        "empty_frames": 0,
        "detection_count": 0,
        "events": [],
        "sample_detections": [],
    }
    vision = None
    frame_counts: list[int] = []
    detection_samples: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        vision = uv.create(config=_configuration(args))

        def on_event(event) -> None:
            events.append({
                "name": event.name,
                "timestamp": event.timestamp,
                "entity_ids": list(event.entity_ids),
                "rule_id": event.data.get("rule_id"),
            })

        def on_scene(scene: uv.SceneState) -> None:
            count = len(scene.entities)
            frame_counts.append(count)
            if count and len(detection_samples) < 3:
                detection_samples.extend(
                    _detection_summary(entity, observation)
                    for entity, observation in zip(scene.entities, scene.observations)
                    if len(detection_samples) < 3
                )

        vision.on("provider_detection", on_event)
        processed = vision.preview(
            max_frames=args.max_frames,
            window_name="UVL Provider Validation",
            on_scene=on_scene,
        )
        result.update({
            "frames_processed": processed,
            "frames_with_detections": sum(count > 0 for count in frame_counts),
            "empty_frames": sum(count == 0 for count in frame_counts),
            "detection_count": sum(frame_counts),
            "events": events,
            "sample_detections": detection_samples,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "status": "PASS" if processed > 0 and len(frame_counts) == processed else "FAIL",
        })
        if result["status"] == "FAIL":
            result["error"] = "No frames were processed or the scene callback did not observe every frame"
    except Exception as exc:
        result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        result["error_chain"] = _exception_chain(exc)
    finally:
        if vision is not None:
            try:
                vision.stop()
            except Exception as exc:
                result["cleanup_error_chain"] = _exception_chain(exc)
                result["status"] = "FAIL"

    print(json.dumps(result, default=str, separators=(",", ":")))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

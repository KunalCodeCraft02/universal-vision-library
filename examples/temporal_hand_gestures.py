"""Preview debounced and held hand gestures from a local video.

Example:
    python examples/temporal_hand_gestures.py input.mp4 --model models/hand_landmarker.task
"""

from __future__ import annotations

import argparse
from pathlib import Path

import universal_vision as uv
from universal_vision.events.models import VisionEvent
from universal_vision.recognition.hand_validation import TemporalHandGestureJSONL
from universal_vision.recognition.temporal_hand_gestures import (
    TemporalGestureEventType, TemporalHandGestureConfig,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True,
                        help="explicit local MediaPipe HandLandmarker .task model")
    parser.add_argument("--jsonl", type=Path,
                        help="optional temporal snapshots and events JSONL output")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--stable-observations", type=int, default=3)
    parser.add_argument("--hold-seconds", type=float, default=1.0)
    parser.add_argument("--max-gap-seconds", type=float, default=0.5)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video does not exist: {args.video}")
    if not args.model.is_file():
        parser.error(f"hand model does not exist: {args.model}")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    try:
        temporal_config = TemporalHandGestureConfig(
            minimum_consecutive_observations=args.stable_observations,
            hold_duration_seconds=args.hold_seconds,
            maximum_observation_gap_seconds=args.max_gap_seconds,
        )
    except ValueError as exc:
        parser.error(str(exc))

    vision = uv.create(config={
        "rule": {"rule_id": "hand_present", "condition": {
            "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"}},
        "input_kind": "video", "input_path": args.video, "modules": ["hands"],
        "hand_model_path": args.model, "hand_temporal_gestures": True,
        "temporal_hand_gesture_config": temporal_config.model_dump(),
    })
    frame_number = 0
    try:
        if args.jsonl:
            with args.jsonl.open("w", encoding="utf-8") as output:
                logger = TemporalHandGestureJSONL(output)
                for event_name in (item.value for item in TemporalGestureEventType):
                    vision.on(event_name, logger.record_event)

                def record_scene(scene) -> None:
                    nonlocal frame_number
                    frame_number += 1
                    logger.record_scene(frame_number, scene)

                frames = vision.preview(max_frames=args.max_frames,
                    show_boxes=True, show_landmarks=True, show_connections=True,
                    show_labels=True, show_tracking_ids=True, show_fps=True,
                    show_frame_number=True, show_hand_features=True, on_scene=record_scene)
        else:
            def record_scene(scene) -> None:
                nonlocal frame_number
                frame_number += 1

            frames = vision.preview(max_frames=args.max_frames,
                show_boxes=True, show_landmarks=True, show_connections=True,
                show_labels=True, show_tracking_ids=True, show_fps=True,
                show_frame_number=True, show_hand_features=True, on_scene=record_scene)
    finally:
        vision.stop()
    print(f"Processed {frames} frames")
    if args.jsonl:
        print(f"Temporal JSONL: {args.jsonl}")
    print(f"Temporal config: observations={temporal_config.minimum_consecutive_observations}, "
          f"hold={temporal_config.hold_duration_seconds}s, "
          f"max_gap={temporal_config.maximum_observation_gap_seconds}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

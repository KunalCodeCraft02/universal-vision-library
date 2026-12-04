"""Preview pose-based raised-hand results from a local video.

Example:
    python examples/raised_hand_recognition.py input.mp4 --model models/pose_landmarker_lite.task
"""

from __future__ import annotations

import argparse
from pathlib import Path

import universal_vision as uv
from universal_vision.recognition.raised_hands import RaisedHandRecognitionJSONL


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="local input video")
    parser.add_argument("--model", type=Path, required=True,
                        help="explicit local MediaPipe PoseLandmarker .task model")
    parser.add_argument("--jsonl", type=Path,
                        help="optional per-person per-frame raised-hand JSONL output")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="MediaPipe detector confidence threshold")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video does not exist: {args.video}")
    if not args.model.is_file():
        parser.error(f"pose model does not exist: {args.model}")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be within [0, 1]")

    vision = uv.create(config={
        "rule": {"rule_id": "body_present", "condition": {
            "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "body"}},
        "input_kind": "video",
        "input_path": args.video,
        "modules": ["body"],
        "pose_model_path": args.model,
        "confidence_threshold": args.confidence,
        "raised_hand_recognition": True,
    })
    output = args.jsonl.open("w", encoding="utf-8") if args.jsonl else None
    logger = RaisedHandRecognitionJSONL(output) if output else None
    frame_number = 0

    def record(scene) -> None:
        nonlocal frame_number
        frame_number += 1
        if logger is not None:
            logger.record_scene(frame_number, scene)

    try:
        print(f"Video: {args.video}")
        print(f"Pose model: {args.model}")
        print(vision.explain())
        frames = vision.preview(max_frames=args.max_frames,
                                show_boxes=True, show_landmarks=True, show_connections=True,
                                show_labels=True, show_tracking_ids=True, show_fps=True,
                                show_frame_number=True, show_hand_features=True,
                                on_scene=record)
    finally:
        if output is not None:
            output.close()
        vision.stop()
    print(f"Processed {frames} frames")
    if args.jsonl:
        print(f"Raised-hand JSONL: {args.jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

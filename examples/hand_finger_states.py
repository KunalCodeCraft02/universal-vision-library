"""Preview deterministic finger states for hands in a local video.

Example:
    python examples/hand_finger_states.py input.mp4 --model models-local/hand/hand_landmarker.task
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import universal_vision as uv
from universal_vision.recognition.hand_validation import (
    HandGestureRecognitionJSONL, HandRecognitionJSONL,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True,
                        help="explicit local MediaPipe HandLandmarker .task model")
    parser.add_argument("--log-jsonl", type=Path,
                        help="JSONL destination (default: VIDEO.hand-finger-states.jsonl)")
    parser.add_argument("--diagnostics-jsonl", type=Path,
                        help="optional per-hand, per-frame geometry diagnostics JSONL")
    parser.add_argument("--gesture-jsonl", type=Path,
                        help="optional per-hand static gesture result JSONL (enables static gesture recognition)")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video does not exist: {args.video}")
    if not args.model.is_file():
        parser.error(f"hand model does not exist: {args.model}")
    default_log_path = args.video.with_suffix(".hand-finger-states.jsonl")
    destinations = [args.log_jsonl or default_log_path]
    destinations.extend(path for path in (args.diagnostics_jsonl, args.gesture_jsonl) if path is not None)
    if len({path.resolve() for path in destinations}) != len(destinations):
        parser.error("recognition, diagnostics, and gesture JSONL outputs must use different paths")

    vision = uv.create(config={
        "rule": {
            "rule_id": "hand_present",
            "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
        },
        "input_kind": "video",
        "input_path": args.video,
        "modules": ["hands"],
        "hand_model_path": args.model,
        "hand_feature_recognition": True,
        "hand_feature_diagnostics": args.diagnostics_jsonl is not None,
        "hand_static_gestures": args.gesture_jsonl is not None,
    })
    log_path = args.log_jsonl or default_log_path
    try:
        with ExitStack() as stack:
            output = stack.enter_context(log_path.open("w", encoding="utf-8"))
            gesture_logger = None
            if args.gesture_jsonl is not None:
                gesture_output = stack.enter_context(args.gesture_jsonl.open("w", encoding="utf-8"))
                gesture_logger = HandGestureRecognitionJSONL(gesture_output)
            if args.diagnostics_jsonl is None:
                logger = HandRecognitionJSONL(output)
                frames = _run_preview(vision, logger, gesture_logger)
            else:
                diagnostic_output = stack.enter_context(args.diagnostics_jsonl.open("w", encoding="utf-8"))
                logger = HandRecognitionJSONL(output, diagnostic_output)
                frames = _run_preview(vision, logger, gesture_logger)
        summary = logger.summary()
    except Exception:
        vision.stop()
        raise
    print(f"Processed {frames} frames")
    print(f"Recognition JSONL: {log_path}")
    if args.diagnostics_jsonl is not None:
        print(f"Geometry diagnostics JSONL: {args.diagnostics_jsonl}")
    if args.gesture_jsonl is not None:
        print(f"Static gesture JSONL: {args.gesture_jsonl}")
    print(f"Hand observations: {summary['hand_observations']}")
    print("Finger-state distribution:")
    for finger, counts in summary["finger_state_distribution"].items():
        print(f"  {finger}: " + ", ".join(f"{state}={counts[state]}" for state in ("EXTENDED", "FOLDED", "UNKNOWN")))
    return 0


def _run_preview(vision, logger, gesture_logger=None):
    frame_number = 0

    def record_scene(scene) -> None:
        nonlocal frame_number
        frame_number += 1
        logger.record_scene(frame_number, scene)
        if gesture_logger is not None:
            gesture_logger.record_scene(frame_number, scene)

    try:
        return vision.preview(show_boxes=True, show_landmarks=True, show_connections=True,
                              show_labels=True, show_tracking_ids=True, show_fps=True,
                              show_frame_number=True, show_hand_features=True,
                              on_scene=record_scene)
    finally:
        vision.stop()


if __name__ == "__main__":
    raise SystemExit(main())

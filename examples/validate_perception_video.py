"""Validate one UVL MediaPipe perception module on a local video file.

Run from the UVL project root, for example:
    python examples/validate_perception_video.py data/videos/bathroom.mp4 --module hands

This uses an explicit declarative ENTITY_PRESENT rule, so it tests the selected
MediaPipe detector and UVL event/preview path without invoking the local LLM.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import threading

import universal_vision as uv


MODULES = {
    "hands": ("hand", "hand_landmarker.task"),
    "face": ("face", "face_landmarker.task"),
    "body": ("body", "pose_landmarker_lite.task"),
}


def project_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    cwd_candidate = (Path.cwd() / path).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (root / path).resolve()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run one UVL hand, face, or pose detector on a video."
    )
    parser.add_argument("video", help="Video file path, e.g. data/videos/bathroom.mp4")
    parser.add_argument("--module", choices=tuple(MODULES), default="hands")
    parser.add_argument("--max-frames", type=int, default=150)
    parser.add_argument("--processing-hz", type=float, default=10.0)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--max-entities", type=int, default=4)
    parser.add_argument("--delegate", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--show-face-mesh", action="store_true",
                        help="draw the dense 478-point face topology when validating the face module")
    args = parser.parse_args()

    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.processing_hz <= 0:
        parser.error("--processing-hz must be positive")

    video_path = project_path(args.video, root)
    if not video_path.is_file():
        parser.error(f"Video file not found: {video_path}")

    entity_type, model_filename = MODULES[args.module]
    model_path = (root / "models" / model_filename).resolve()
    if not model_path.is_file():
        parser.error(f"Required {args.module} model not found: {model_path}")

    # Explicit rules bypass language-model inference and isolate the detector test.
    rule = {
        "rule_id": f"{args.module}_present",
        "condition": {
            "kind": "CONDITION",
            "operator": "ENTITY_PRESENT",
            "entity_type": entity_type,
        },
    }

    config = uv.VisionConfig(
        rule=rule,
        input_kind="video",
        input_path=video_path,
        modules=(args.module,),
        hand_model_path=(root / "models" / "hand_landmarker.task").resolve(),
        face_model_path=(root / "models" / "face_landmarker.task").resolve(),
        pose_model_path=(root / "models" / "pose_landmarker_lite.task").resolve(),
        object_model_path=(root / "models" / "efficientdet_lite0.tflite").resolve(),
        processing_hz=args.processing_hz,
        confidence_threshold=args.confidence,
        max_entities=args.max_entities,
        delegate=args.delegate,
        debug=True,
    )

    vision = uv.create(config=config)
    event_count = 0
    event_lock = threading.Lock()

    def on_detection(event) -> None:
        nonlocal event_count
        with event_lock:
            event_count += 1
            number = event_count
        print(
            f"[event {number}] t={event.timestamp:.2f}s "
            f"rule={event.name} entities={event.entity_ids}",
            flush=True,
        )

    vision.on("condition_detected", on_detection)

    print("\nUVL perception validation", flush=True)
    print(f"Module:       {args.module}", flush=True)
    print(f"Entity type:  {entity_type}", flush=True)
    print(f"Model:        {model_path}", flush=True)
    print(f"Video:        {video_path}", flush=True)
    print(f"Max frames:   {args.max_frames}", flush=True)
    print("\nCompiled rule:", flush=True)
    print(vision.explain(), flush=True)
    print("\nStarting preview. Press q in the preview window to stop early.\n", flush=True)

    frames_processed = vision.preview(max_frames=args.max_frames, show_landmarks=True,
                                      show_connections=True,
                                      show_face_mesh=args.show_face_mesh)
    print(f"\nFrames processed: {frames_processed}", flush=True)
    print(f"Events received:  {event_count}", flush=True)
    print(f"Dropped events:   {vision.dropped_events}", flush=True)
    if vision.callback_errors:
        print("Callback errors:", *vision.callback_errors, sep="\n- ", flush=True)

    if event_count == 0:
        print(
            "No matching entity event was emitted in this clip. "
            "Check that the selected entity is visible, large enough, and not occluded; "
            "then try another clip before treating this as a detector failure.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Preview local video with an explicit hand rule and existing hand model.

Example:
    python examples/quick_start.py input.mp4 --model models-local/hand/hand_landmarker.task
"""

from __future__ import annotations

import argparse
from pathlib import Path

import universal_vision as uv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="local input video")
    parser.add_argument("--model", type=Path, required=True,
                        help="existing local MediaPipe Hand Landmarker .task model")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video does not exist: {args.video}")
    if not args.model.is_file():
        parser.error(f"hand model does not exist: {args.model}")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")

    vision = uv.create(config={
        "rule": {
            "rule_id": "hand_present",
            "event_name": "hand_seen",
            "condition": {
                "kind": "CONDITION",
                "operator": "ENTITY_PRESENT",
                "entity_type": "hand",
            },
        },
        "input_kind": "video",
        "input_path": args.video,
        "modules": ["hands"],
        "hand_model_path": args.model,
        "hand_feature_recognition": True,
        "hand_static_gestures": True,
        "hand_temporal_gestures": True,
    })
    vision.on("hand_seen", lambda event: print("Detected hand:", event.entity_ids))

    def report_scene(scene: uv.SceneState) -> None:
        print(f"{scene.timestamp:.3f}s: {len(scene.entities)} entities, "
              f"{len(scene.observations)} observations")

    try:
        frames = vision.preview(max_frames=args.max_frames, show_hand_features=True,
                                on_scene=report_scene)
    finally:
        vision.stop()
    print(f"Processed {frames} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

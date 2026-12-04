"""Run the explicitly selected optional Ultralytics backend on a local video."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import universal_vision as uv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True,
                        help="local YOLO26n object-detection checkpoint (.pt); never downloaded")
    parser.add_argument("--device", default="cpu", help="cpu or explicit CUDA device such as cuda:0")
    parser.add_argument("--track", action="store_true", help="enable native Ultralytics tracking")
    parser.add_argument("--tracker", choices=("botsort.yaml", "bytetrack.yaml", "ocsort.yaml"),
                        default="botsort.yaml")
    parser.add_argument("--log-tracks", nargs="?", const="", default=None, metavar="JSONL",
                        help="write object observations to JSONL (default: VIDEO.tracks.jsonl)")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video file does not exist: {args.video}")
    if not args.model.is_file():
        parser.error(f"model checkpoint does not exist: {args.model}")

    vision = uv.create(config={
        "rule": {
            "rule_id": "objects_present",
            "condition": {
                "kind": "CONDITION",
                "operator": "ENTITY_PRESENT",
                "entity_type": "object",
            },
        },
        "input_kind": "video",
        "input_path": args.video,
        "provider_backends": [{
            "provider": "ultralytics",
            "backend": "objects",
            "model_path": args.model,
            "device": args.device,
            "tracking_enabled": args.track,
            "tracker_configuration": args.tracker,
        }],
    })
    started = time.perf_counter()
    track_counts: Counter[str] = Counter()
    missing_id_frames: list[int] = []
    total_observations = 0
    logged_frame_count = 0
    log_path = (Path(args.log_tracks) if args.log_tracks else args.video.with_suffix(".tracks.jsonl")) \
        if args.log_tracks is not None else None
    log_file = log_path.open("w", encoding="utf-8") if log_path is not None else None

    def log_scene(scene) -> None:
        nonlocal total_observations, logged_frame_count
        logged_frame_count += 1
        objects = [(entity, observation) for entity, observation in
                   zip(scene.entities, scene.observations) if entity.entity_type.value == "object"]
        missing = False
        for entity, observation in objects:
            native_id = observation.attributes.get("native_tracking_id")
            if native_id is None:
                missing = True
            else:
                track_counts[str(native_id)] += 1
            total_observations += 1
            log_file.write(json.dumps({
                "frame_number": logged_frame_count,
                "timestamp": scene.timestamp,
                "object_class": entity.label,
                "native_tracking_id": native_id,
                "provider": observation.attributes.get("provider"),
                "stream_id": observation.attributes.get("stream_id"),
                "confidence": observation.confidence,
            }, separators=(",", ":")) + "\n")
        if missing:
            missing_id_frames.append(logged_frame_count)

    try:
        frame_count = vision.preview(
            show_boxes=True,
            show_labels=True,
            show_confidence=True,
            show_tracking_ids=args.track,
            show_fps=True,
            show_frame_number=True,
            on_scene=log_scene if log_file is not None else None,
        )
    finally:
        vision.stop()
        if log_file is not None:
            log_file.close()
    elapsed = time.perf_counter() - started
    fps = frame_count / elapsed if elapsed > 0 else 0.0
    print(f"Processed {frame_count} frames in {elapsed:.2f}s ({fps:.2f} frames/s)")
    print("Track IDs appear only when Ultralytics returns native tracker IDs.")
    if log_path is not None:
        print(f"Track observations: {log_path}")
        print(f"Total frames: {frame_count}")
        print(f"Total tracked observations: {sum(track_counts.values())}")
        print(f"Unique tracking IDs: {len(track_counts)}")
        print("Observations per tracking ID: " + json.dumps(dict(sorted(track_counts.items()))))
        print("Frames with an absent tracking ID: " + json.dumps(missing_id_frames))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

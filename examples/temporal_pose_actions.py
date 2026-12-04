"""Preview debounced raising/lowering actions from a local video.

Example: python examples/temporal_pose_actions.py clip.mp4 --model models/pose_landmarker_lite.task
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import universal_vision as uv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, required=True, help="explicit local MediaPipe PoseLandmarker model")
    parser.add_argument("--jsonl", type=Path, help="optional per-frame snapshots and action events")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--stable-observations", type=int, default=3)
    parser.add_argument("--max-gap-seconds", type=float, default=.5)
    args = parser.parse_args()
    if not args.video.is_file(): parser.error(f"video does not exist: {args.video}")
    if not args.model.is_file(): parser.error(f"pose model does not exist: {args.model}")
    config = {"minimum_consecutive_observations": args.stable_observations,
              "maximum_observation_gap_seconds": args.max_gap_seconds}
    vision = uv.create(config={"rule":{"rule_id":"body_present","condition":{"kind":"CONDITION",
        "operator":"ENTITY_PRESENT","entity_type":"body"}},"input_kind":"video","input_path":args.video,
        "modules":["body"],"pose_model_path":args.model,"temporal_pose_actions":True,
        "temporal_pose_action_config":config})
    output = args.jsonl.open("w", encoding="utf-8") if args.jsonl else None
    frame_number = 0
    previous_timestamp = None

    def record(scene):
        nonlocal frame_number, previous_timestamp
        frame_number += 1
        fps = (1 / (scene.timestamp - previous_timestamp)
               if previous_timestamp is not None and scene.timestamp > previous_timestamp else 0.0)
        previous_timestamp = scene.timestamp
        for entity in scene.entities:
            obs = next((o for o in scene.observations if o.entity_id == entity.entity_id), None)
            data = obs.attributes.get("temporal_pose_actions") if obs else None
            if not isinstance(data, dict): continue
            print(f"{scene.timestamp:.3f}s {fps:.1f} FPS track={entity.tracking_id} "
                  f"left={_side(data,'left')} right={_side(data,'right')}")
            if output:
                output.write(json.dumps({"record_type":"snapshot","frame_number":frame_number,
                    "timestamp":scene.timestamp,"tracking_id":entity.tracking_id,"result":data},separators=(",",":"))+"\n")
                for event in data.get("events", []):
                    print(f"  {event['event_type']} {event['side']}")
                    output.write(json.dumps({"record_type":"event","event":event},separators=(",",":"))+"\n")

    try:
        print(f"Video: {args.video}\nProvider: MediaPipe pose\nModel: {args.model}")
        frames = vision.preview(max_frames=args.max_frames, show_boxes=True, show_landmarks=True,
            show_connections=True, show_labels=True, show_tracking_ids=True, show_fps=True,
            show_frame_number=True, on_scene=record)
    finally:
        if output: output.close()
        vision.stop()
    print(f"Processed {frames} frames")
    return 0


def _side(data, side):
    item = data[side]
    stable = item.get("current_stable_state") or "UNESTABLISHED"
    pending = item.get("pending_candidate")
    return f"{stable}" + (f" pending={pending} ({item['consecutive_observations']})" if pending else "")


if __name__ == "__main__":
    raise SystemExit(main())

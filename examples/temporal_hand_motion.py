"""Preview deterministic lateral hand motion recognition from a local video.

Usage: python examples/temporal_hand_motion.py input.mp4 --model models/hand_landmarker.task
"""
from __future__ import annotations
import argparse
from pathlib import Path
import universal_vision as uv
from universal_vision.events.models import VisionEvent
from universal_vision.recognition.temporal_hand_motion import (
    HandMotionEvent, HandMotionEventType, TemporalHandMotionConfig, TemporalHandMotionJSONL,
)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("--model",type=Path,required=True,help="explicit local MediaPipe Hands model")
    parser.add_argument("--jsonl",type=Path,help="optional motion snapshots and events JSONL")
    parser.add_argument("--max-frames",type=int)
    parser.add_argument("--minimum-reversals",type=int,default=3)
    parser.add_argument("--minimum-amplitude",type=float,default=.5)
    parser.add_argument("--window-seconds",type=float,default=1.5)
    parser.add_argument("--max-gap-seconds",type=float,default=.5)
    parser.add_argument("--inactivity-seconds",type=float,default=.75)
    args=parser.parse_args()
    if not args.video.is_file(): parser.error(f"video does not exist: {args.video}")
    if not args.model.is_file(): parser.error(f"model does not exist: {args.model}")
    if args.max_frames is not None and args.max_frames<1: parser.error("--max-frames must be positive")
    try:
        config=TemporalHandMotionConfig(minimum_direction_reversals=args.minimum_reversals,
            minimum_normalized_lateral_amplitude=args.minimum_amplitude,
            observation_window_seconds=args.window_seconds, maximum_observation_gap_seconds=args.max_gap_seconds,
            inactivity_timeout_seconds=args.inactivity_seconds)
    except ValueError as exc: parser.error(str(exc))
    vision=uv.create(config={"rule":{"rule_id":"hand_present","condition":{"kind":"CONDITION","operator":"ENTITY_PRESENT","entity_type":"hand"}},
        "input_kind":"video","input_path":args.video,"modules":["hands"],"hand_model_path":args.model,
        "hand_temporal_motion":True,"temporal_hand_motion_config":config.model_dump()})
    count=0
    def show_event(event: VisionEvent):
        motion_event = HandMotionEvent.model_validate(event.data)
        print(f"{motion_event.timestamp:.3f}s {motion_event.event_type.value} {motion_event.handedness} "
              f"track={motion_event.tracking_id} reversals={motion_event.direction_reversal_count} "
              f"amplitude={motion_event.measured_amplitude:.2f} palm widths")
    for kind in HandMotionEventType:
        vision.on(kind.value, show_event)
    try:
        if args.jsonl:
            with args.jsonl.open("w",encoding="utf-8") as output:
                logger=TemporalHandMotionJSONL(output)
                for kind in HandMotionEventType:
                    vision.on(kind.value,logger.record_event)
                def scene_callback(scene):
                    nonlocal count
                    count+=1; logger.record_scene(count,scene)
                frames=vision.preview(max_frames=args.max_frames,show_boxes=True,show_landmarks=True,
                    show_connections=True,show_labels=True,show_tracking_ids=True,show_fps=True,
                    show_frame_number=True,show_hand_features=True,on_scene=scene_callback)
        else:
            frames=vision.preview(max_frames=args.max_frames,show_boxes=True,show_landmarks=True,
                show_connections=True,show_labels=True,show_tracking_ids=True,show_fps=True,
                show_frame_number=True,show_hand_features=True)
    finally: vision.stop()
    print(f"Processed {frames} frames; source timestamps drive motion analysis")
    if args.jsonl: print(f"Motion JSONL: {args.jsonl}")
    return 0

if __name__=="__main__": raise SystemExit(main())

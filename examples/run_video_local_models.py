
import argparse
from pathlib import Path

import universal_vision as uv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("--max-frames", type=int, default=150)
    args = parser.parse_args()

    video_path = Path(args.video).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    config = uv.VisionConfig(
        instruction="Detect visible objects",
        input_kind="video",
        input_path=video_path,
        modules=("objects",),
        llm_model_path=Path(
            "models/SmolLM2-135M-Instruct-Q3_K_M.gguf"
        ),
        object_model_path=Path(
            "models/efficientdet_lite0.tflite"
        ),
        processing_hz=10,
        debug=True,
    )

    vision = uv.create(config=config)

    vision.on(
        "condition_detected",
        lambda event: print(
            f"[{event.timestamp:.2f}s] "
            f"{event.name} | entities={event.entity_ids}"
        ),
    )

    print("\nUVL compiled instruction:")
    print(vision.explain())

    print("\nStarting video inference...")
    processed = vision.preview(max_frames=args.max_frames)

    print(f"\nVideo processing completed. Frames processed: {processed}")


if __name__ == "__main__":
    main()

"""Save a reusable local session configuration and load a fresh session."""

import argparse
import universal_vision as uv

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="vision-settings.json")
parser.add_argument("--camera", type=int, default=0)
args = parser.parse_args()

config = uv.VisionConfig(
    instruction="Detect visible hands",
    camera_index=args.camera,
    modules=("hands",),
    delegate="CPU",
    processing_hz=15,
    debug=True,
)
vision = uv.create(config=config)
vision.save_config(args.config)
loaded = vision.load_config(args.config)
vision.stop()  # release the original session before using its saved copy
loaded.on("condition_detected", lambda event: print(event))
loaded.preview()

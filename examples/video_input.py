"""Process an existing video file with the local object detector."""

import argparse
import universal_vision as uv

parser = argparse.ArgumentParser()
parser.add_argument("video")
args = parser.parse_args()

vision = uv.create("Detect visible objects", source=uv.Video(args.video))
vision.on("condition_detected", lambda event: print(event))
vision.start()

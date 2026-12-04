"""Inspect one image using the face landmarker and the public preview."""

import argparse
import universal_vision as uv

parser = argparse.ArgumentParser()
parser.add_argument("image")
args = parser.parse_args()

vision = uv.create("Detect visible faces", source=uv.Image(args.image))
print(vision.explain())
vision.preview()

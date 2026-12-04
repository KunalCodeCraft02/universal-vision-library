"""Natural-language hand-presence detection on the default webcam."""

import universal_vision as uv

vision = uv.create("Detect visible hands")


@vision.on("condition_detected")
def announce(event):
    print("Detected:", event)


print(vision.explain())
vision.start()

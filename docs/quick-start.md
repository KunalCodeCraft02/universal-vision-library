# Quick start

This walkthrough processes a local video with the explicit hand-presence rule.
It avoids the language-model server, then enables existing hand-feature,
static-gesture, and temporal-gesture recognition. No model is downloaded by
UVL.

## Install and provide assets

Use Python 3.11 or newer, install the MediaPipe/OpenCV extra, and obtain an
existing local MediaPipe Hand Landmarker model as described in
[models/README.md](../models/README.md):

```powershell
python -m pip install -e ".[perception]"
```

Run the example with your own local video and model:

```powershell
python examples/quick_start.py path\to\video.mp4 --model models-local\hand\hand_landmarker.task
```

Preview opens a GUI window and requires OpenCV GUI support. Press `q` to stop.
For headless processing, use `Vision.start()` with event handlers; that API
does not deliver scene callbacks.

## Webcam quick start

With the existing local model at `models/hand_landmarker.task` and a GUI-capable
OpenCV installation, run the bounded webcam example from the project root:

```powershell
.\.venv\Scripts\python.exe examples\webcam_quick_start.py --camera 0
```

Camera index 0 is the default. Use `--camera N` to select another non-negative
index and `--duration N` for a shorter run; the duration cannot exceed 30
seconds. Press `q` in the preview to stop sooner. The example uses UVL's
explicit hand-presence rule, MediaPipe provider, per-frame scene callback,
event callback, and annotated preview. Webcam frames remain in memory and are
not written to disk.

The hand adapter supplies 21 landmarks and handedness confidence, but does not
provide a separate detection-confidence value; the example reports that value
as unavailable rather than estimating it. A hand-presence event is emitted on
the rule transition, not for every frame that continues to contain a hand.
See [the public API guide](public-api.md) for camera sources, callbacks, preview,
and lifecycle details.

## What the example demonstrates

[examples/quick_start.py](../examples/quick_start.py) configures an explicit
rule, an existing local video and hand model, static/temporal gesture
recognition, a rule-event callback, and `Vision.preview(on_scene=...)`.
[examples/webcam_quick_start.py](../examples/webcam_quick_start.py) applies the
same public workflow to a bounded live webcam session.
`SceneState` is the provider-independent output contract. The event handler
runs on UVL's bounded callback worker; the per-frame scene callback is
synchronous on the preview processing path.

To process a still image, replace the video input with
`uv.Image("path/to/image.jpg")` in a `uv.create(..., source=...)` call. For
additional runnable workflows see [examples/README.md](../examples/README.md):

- [Static finger and hand gestures](../examples/hand_finger_states.py)
- [Temporal hand gestures](../examples/temporal_hand_gestures.py)
- [Lateral hand motion](../examples/temporal_hand_motion.py)
- [Raised-hand recognition](../examples/raised_hand_recognition.py)

Gesture labels and motion recognition are opt-in. Static hand labels currently
include `PEACE_SIGN`, `POINTING`, and `OPEN_PALM`; closed fist and pinch are not
supported. Temporal hand gestures debounce those existing labels rather than
adding new ones. The lateral `WAVING` recognizer is experimental: its defaults
are provisional and the documented real-video tests do not establish
real-world accuracy or reliable inactivity-based endings.

## API maturity and providers

Use `universal_vision`'s documented exports (`uv.create`, `uv.Vision`,
`uv.VisionConfig`, source constructors, and scene/event types) for application
code. The explicit `VisionConfig.provider_backends` records are the supported
way to select documented optional providers. Examples are in the
[Ultralytics provider guide](ultralytics-provider.md).

Direct `PerceptionManager` registration and implementation-module backend
protocols under `universal_vision.perception.*` are advanced extension points,
not stable top-level APIs. Optional provider packages and their licenses are
independent of UVL's core installation. See the
[public API guide](public-api.md) for the API boundary and limitations.

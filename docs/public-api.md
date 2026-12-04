# Public Python API

The public session API is exported from `universal_vision` as `uv.create`, `uv.Camera`, `uv.Video`, `uv.Image`, `uv.Vision`, and `uv.VisionConfig`.

## Natural-language session

```python
import universal_vision as uv

vision = uv.create("Detect visible hands")

@vision.on("condition_detected")
def on_detection(event):
    print(event)

print(vision.explain())
vision.start()  # blocking; returns at end of media or after vision.stop()
```

`create()` compiles the instruction immediately. `start()` opens the selected source, initializes only backends required by the compiled rule, then processes frames. The default source is camera 0. Call `vision.stop()` from another thread to request shutdown while `start()` is blocking. The session releases its camera and enabled detector resources when it ends. Event handlers run on a bounded background worker, not the frame-processing thread; inspect `callback_errors` and `dropped_events` for delivery issues.

Handlers are filtered by event name. When a rule has no explicit `event_name`, the default `condition_detected` subscription receives it (the event itself retains the rule ID as its name). Multiple handlers may subscribe to one event:

```python
vision.on("condition_detected", first_handler)
vision.on("condition_detected", second_handler)
vision.off("condition_detected", first_handler)  # omit the callback to remove all
```

## Sources and preview

```python
camera = uv.Camera(camera_index=1, width=1280, height=720)
video = uv.Video("input.mp4")
image = uv.Image("still.jpg")

vision = uv.create("Detect visible objects", source=video)
vision.start()
```

`vision.preview()` runs the same processing path and draws boxes for
observations that have them. It can also provide the immutable standardized
scene for each processed frame:

```python
def inspect_scene(scene: uv.SceneState) -> None:
    print(scene.timestamp, len(scene.entities), len(scene.observations))

vision.preview(on_scene=inspect_scene)
```

The scene callback runs on the preview processing path; keep it short and
non-blocking. Use the `Vision.on(...)` event handlers for asynchronous rule
events. Press `q` to stop camera/video preview. Image preview waits for a key.
Preview requires OpenCV with GUI support; `Vision.start()` is the headless
event-processing API and does not provide scene callbacks. If the GUI backend
cannot display or poll the preview window, `preview()` raises
`PreviewUnavailableError` and releases the session resources. Camera open and
capture failures are surfaced as `CameraUnavailableError`.

## Explicit rules

Applications with a fixed rule can skip the LLM:

```python
rule = {
    "rule_id": "hand_present",
    "condition": {
        "kind": "CONDITION",
        "operator": "ENTITY_PRESENT",
        "entity_type": "hand",
    },
}
vision = uv.create(rule=rule, source=uv.Camera())
```

Explicit rules pass through the same schema compiler and registered capability checks.

## Configuration, debug, and delegates

`VisionConfig` is a strict Pydantic model for one instruction or rule, input source, local model paths/endpoint, enabled detector modules, CPU/GPU delegate, confidence threshold, processing frequency, and debug mode.

```python
config = uv.VisionConfig(
    instruction="Detect visible hands",
    modules=("hands",),
    delegate="CPU",
    processing_hz=15,
    debug=True,
)
vision = uv.create(config=config)
vision.save_config("vision-settings.json")
fresh_session = vision.load_config("vision-settings.json")
```

`load_config` returns a new session. Callbacks and custom detector managers are not serialized. `delegate="GPU"` requests MediaPipe's GPU delegate; actual support depends on MediaPipe build, hardware, and drivers. Configure llama.cpp CPU/GPU execution independently when launching its server.

## Supported operations

The public layer exposes only capabilities declared by configured adapters. Current adapters emit entities, tracking IDs, normalized boxes/landmarks, object labels, face blendshapes, hand handedness, and pose visibility/presence values. They do not currently produce closed-fist/gesture labels, eye-state labels, arm-raised/posture labels, or person-object interaction relationships. Such requests raise `UnsupportedDetectionError`; they are never approximated. In particular, the requested “raise both hands above the head and hold for 3 seconds” behavior cannot work until arm-position perception is implemented.

## Public, advanced, and experimental surfaces

The supported public Python surface is the names listed in
`universal_vision.__all__`, plus the documented `VisionConfig` fields,
declarative rule format, source constructors, scene values, and event
callbacks. These are the surfaces intended for ordinary application code.
Optional provider selection through `VisionConfig.provider_backends` is
documented in the [Ultralytics provider guide](ultralytics-provider.md).

Custom detector integration through `PerceptionManager`, backend protocols,
and adapter internals is an advanced extension surface in
`universal_vision.perception.*`; it is not re-exported as a stable top-level
API. Prefer supported `VisionConfig` provider records where available.

Hand-feature, static/temporal gesture, temporal hand-motion, raised-hand, and
temporal pose-action recognition are explicit opt-ins. Their scope and
validation evidence are documented individually. In particular, lateral
`WAVING` recognition is not a general action-recognition system, and the
real-video lifecycle evidence does not establish accuracy across people,
cameras, or environments. See the [quick-start capability guide](quick-start.md)
and the individual recognition documents before relying on these outputs.

## Public exceptions

Errors derive from `uv.VisionError`: `ModelUnavailableError`, `LocalLLMUnavailableError`, `InvalidInstructionError`, `ClarificationRequiredError`, `UnsupportedDetectionError`, `MissingDetectorError`, `CameraUnavailableError`, `InvalidCallbackError`, `InvalidConfigurationError`, and `PreviewUnavailableError`. A clarification exception exposes its concise `question`. Messages describe the user-facing issue; detailed diagnostics are logged when debug mode is enabled.

Install optional dependencies and download model assets as described in `models/README.md` and `docs/local-instruction-compiler.md`. UVL does not download AI or detector weights automatically.

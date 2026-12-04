# Troubleshooting

## Optional dependency is missing

The core install deliberately excludes video and provider dependencies. For
MediaPipe camera, image, or video processing, install `.[perception]`. Preview
also requires OpenCV with GUI support; a headless OpenCV build cannot open a
preview window. A core-only application can still use rule and scene contracts
and model-free recognition components.

Provider errors are explicit. Install only the extra needed for the provider
you enabled, and avoid mixing the large Ultralytics/PyTorch stack into the
MediaPipe environment unless that combination has been validated for your
deployment.

## Model path is missing or invalid

Check that the configured path exists and points to a model compatible with
the selected provider. UVL intentionally does not download weights or replace
missing paths with a different model. Use
[models/README.md](../models/README.md) to identify supported model assets and
their provenance.

## Natural-language instruction is unavailable

Natural-language compilation requires both a local GGUF model path and a
running llama.cpp-compatible server at the configured endpoint. Installing
the perception extra does not provide either. Use an explicit declarative
rule (`uv.create(rule=...)`) if language-model compilation is not needed.
See [local instruction compiler](local-instruction-compiler.md).

## Instruction or rule is unsupported

UVL validates rule requirements against the enabled provider capabilities.
Unsupported operations raise a public error; they are not guessed or
approximated. Check the
[supported operations](public-api.md#supported-operations), configure a
provider that supplies the required feature, or simplify the requested rule.
Closed-fist and pinch recognition and person-object interaction are not
currently provided.

## No scene callback during `start()`

`Vision.start()` is the blocking event-processing API. Use
`Vision.preview(on_scene=callback)` for scene snapshots; preview requires a
GUI-capable OpenCV installation. For headless frame processing, use the
documented low-level `VisionEngine.process(frame)` contract where appropriate.

## Event callbacks appear delayed or missing

Public event handlers run on a bounded worker, not the frame-processing
thread. Keep handlers short; inspect `vision.callback_errors` and
`vision.dropped_events` for failures or backpressure. Preview scene callbacks
are synchronous and should also return quickly.

## Hand-motion results are uncertain

Temporal waving uses source timestamps, existing hand landmarks, and existing
tracking identities. It does not join replacement IDs or convert unknown
observations into stationary holds. Read
[temporal hand motion](temporal-hand-motion.md) for operating thresholds,
interruption behavior, validation evidence, and limitations; do not treat a
single detection or synthetic test as an accuracy claim.

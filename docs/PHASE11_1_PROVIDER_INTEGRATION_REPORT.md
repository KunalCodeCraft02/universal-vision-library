# Phase 11.1 — Real Provider Integration Validation

**Result: PASS for the exercised provider-integration scope**

**Validation date:** 2026-12-04

**Base commit:** `803cc07266744586b1f254f3f8b7094060bdce7b`
**Tested branch:** `main`

This report records actual local-model inference through UVL adapters and its public API. A passing inference establishes compatibility and data plumbing only; it is not evidence of recognition accuracy. No labelled ground truth was available, so no accuracy percentage or general real-world accuracy claim is made.

## Environments

The environments remained separate. No packages, Python runtimes, or model weights were installed, upgraded, or replaced.

| Environment | Python | Relevant installed packages | Deliberately absent optional packages | Import / dependency status |
|---|---|---|---|---|
| `.venv` | 3.11.9 | UVL 0.1.0, MediaPipe 1.2.3, OpenCV 5.1.0.95, NumPy 2.4.6, Pydantic 2.14.4 | PyTorch, torchvision, Ultralytics | UVL and MediaPipe imports succeeded; `pip check` reported no broken requirements. |
| `.venv-yolo` | 3.11.9 | UVL 0.1.0, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, Ultralytics 8.4.220, OpenCV 5.1.0.95, NumPy 2.4.6, Pydantic 2.14.4 | MediaPipe; pytest | UVL and Ultralytics imports succeeded; `pip check` reported no broken requirements. Pytest was not installed in this environment and was not added. |

Both environments were exercised independently: MediaPipe inference worked in `.venv`, and YOLO inference worked in `.venv-yolo`. Calling a provider whose optional runtime was absent produced a `MissingDetectorError` with the underlying optional-dependency cause; the unrelated provider remained usable in its own environment.

## Local model inventory

Sizes and SHA-256 values were recorded from the existing files. No weights were modified or committed.

| Local asset | Size (bytes) | Adapter / role | Load and inference result | SHA-256 |
|---|---:|---|---|---|
| `models/hand_landmarker.task` | 7,819,105 | `MediaPipeHandLandmarker` | Loaded; real video inference and public API validation passed. | `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1` |
| `models/pose_landmarker_lite.task` | 5,777,746 | `MediaPipePoseLandmarker` | Loaded; real video inference and public API validation passed. | `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A` |
| `models/face_landmarker.task` | 3,758,596 | `MediaPipeFaceLandmarker` | Loaded and ran; no faces were detected in the tested footage. Positive face-landmark conversion was therefore not observed. | `64184E229B263107BC2B804C6625DB1341FF2BB731874B0BCC2FE6544E0BC9FF` |
| `models/efficientdet_lite0.tflite` | 13,836,895 | `MediaPipeObjectDetector` | Loaded; real video inference and public API validation passed. | `40338EDF5EC70D43E318B0A716A84D4564CD1802759A7A07170C7E43796DBF58` |
| `models-local/yolo26n.pt` | 5,544,453 | `UltralyticsYOLOBackend` | Loaded on CPU; real video inference and public API validation passed. | `9B09CC8BF347F0FC8A5F7657480587F25DB09B34BF33B0652110FB03A8AD4FEF` |
| `models/SmolLM2-135M-Instruct-Q3_K_M.gguf` | 93,511,232 | `LocalLLMProvider` language-model asset; not a perception adapter | Not loaded or tested in this perception integration phase. | `61C69FC5CE91982E26C625D43BE5C3C7F0F774DA22F4FA4E45C37A80A22DDAD4` |

No Holistic model bundle was present in `models/` or `models-local/`; the Holistic adapter was not tested. `models/README.md` documents that model weights are local optional assets and that adapters do not download them at runtime.

## Video inputs

All seven local MP4 files were opened for metadata inspection. Metadata below is from the local files, not inferred from documentation.

| Video | Dimensions | FPS | Frames |
|---|---:|---:|---:|
| `hand_fist.mp4` | 4096 × 2160 | 25 | 472 |
| `hand_gestures.mp4` | 2160 × 3840 | 25 | 256 |
| `hand_index.mp4` | 3840 × 2160 | 25 | 179 |
| `hand_open.mp4` | 3840 × 2160 | 30 | 247 |
| `hand_peace.mp4` | 1920 × 1080 | 25 | 192 |
| `hand_three.mp4` | 2160 × 3840 | 23.976 | 240 |
| `video2.mp4` | 1920 × 1080 | 25 | 192 |

`hand_gestures.mp4` was the primary inference clip. It is 10.24 seconds long; `hand_three.mp4` is approximately 10.01 seconds. The media shows close-up hand/gesture footage. These clips were used to validate adapter output, not as labelled accuracy data.

## Actual inference and standardized output

| Provider / task | Input and frames | Frames with detections | Observed standardized result |
|---|---|---:|---|
| MediaPipe Hands | First 12 frames of `hand_gestures.mp4` | 12 / 12 | 12 hand detections; `hand_21` topology and 21 landmarks; normalized bounding boxes; handedness `Right`. The same `track-00000001` identity persisted over the 12-frame sample. Detection confidence is `null` in this adapter; handedness confidence was about 0.994 on the first observation. |
| MediaPipe Pose | First 20 frames of each of the seven videos (140 total) | 73 / 140 | 73 pose detections with 33 `pose_33` landmarks; normalized coordinates and landmark visibility/presence values were present. Detection-level confidence is `null`. |
| MediaPipe Face | First 20 frames of each of the seven videos (140 total) | 0 / 140 | All frames were processed and empty outputs were handled. No positive face mapping can be claimed from this footage. |
| MediaPipe Object | First 12 frames of `hand_gestures.mp4` | 12 / 12 | 12 object detections labelled `person`, normalized boxes, confidence about 0.654. |
| Ultralytics YOLO26n | First 20 frames of `hand_gestures.mp4`, CPU | 20 / 20 | 20 object detections labelled `person`, class ID 0, confidence about 0.891 on the first observation, normalized boxes and 2160 × 3840 image dimensions. |

The pose detections by clip were: `hand_fist.mp4` 0/20, `hand_gestures.mp4` 2/20, `hand_index.mp4` 14/20, `hand_open.mp4` 19/20, `hand_peace.mp4` 9/20, `hand_three.mp4` 20/20, and `video2.mp4` 9/20. These are counts from sampled frames, not accuracy measurements.

The public API was exercised using `uv.create(...)`, a local video source, the configured provider backend, `Vision.preview(on_scene=...)`, and `Vision.on(...)` callbacks. The reusable validation script produced passing public-API runs for hands, pose, face, MediaPipe objects, and YOLO. A representative rerun after finalizing the script processed 12 frames for hands and 12 for YOLO; each had detections on all 12 frames. Pose and MediaPipe object public-API runs also returned detections; the face run delivered empty scenes without errors. Each non-empty rule run emitted one `provider_detection` callback at the initial frame timestamp (0.0); callbacks are rule events, not one callback per detection frame. The per-frame scene callback supplied the frame counts.

### Empty frames and stream lifecycle

- The face provider returned empty results for 140 actual video frames and remained safe through the public scene path.
- A blank 640 × 480 image passed through the loaded YOLO backend and returned an empty detection batch without crashing.
- With YOLO tracking enabled, three video frames carried stream generation 0. After `reset_stream(stream_id)`, the next three carried generation 1 and distinct generation-qualified tracking IDs. The old stream identity was not reused.
- `VisionEngine.close()` invokes temporal-recognition finalization. Temporal hand-motion, hand-gesture, and pose lifecycle/reset tests passed in the full suite. This phase did not enable a temporal recognizer on the provider-validation video runs; real-video temporal output was not assessed.

## Failure handling and code corrections

The public API was verified to expose actionable failures:

- A nonexistent video path becomes `InvalidConfigurationError` and includes the path.
- A nonexistent local perception model becomes `ModelUnavailableError` and includes the model path.
- A corrupt MediaPipe model was passed through the public validation script; its JSON error chain identified `ModelUnavailableError`, the adapter's load failure, and the underlying invalid-archive error.
- An unsupported provider configuration reports its validation detail.
- In an environment without a provider's optional runtime, UVL reports `MissingDetectorError` with the cause instead of preventing the other provider from being used in its separate environment.

Two narrowly scoped changes were required in [`universal_vision/api.py`](../universal_vision/api.py): preserve Pydantic configuration details, and classify missing video/model files, model initialization failures, and missing optional MediaPipe dependencies accurately. Regression coverage was added in [`tests/test_public_api.py`](../tests/test_public_api.py). No detection thresholds, model weights, recognition algorithms, or public method signatures changed.

## Reproducibility

The bounded public-API script is [`scripts/validate_providers.py`](../scripts/validate_providers.py). It requires an existing model, existing video, selected provider/task, and a positive frame limit; it does not download assets or install dependencies. It prints structured JSON counts, sample standardized detections, event callbacks, elapsed wall time, and exception causes.

```powershell
.\.venv\Scripts\python.exe scripts\validate_providers.py --provider mediapipe --task hands --model models\hand_landmarker.task --video data\videos\hand_gestures.mp4 --max-frames 12
.\.venv\Scripts\python.exe scripts\validate_providers.py --provider mediapipe --task pose --model models\pose_landmarker_lite.task --video data\videos\hand_gestures.mp4 --max-frames 12
.\.venv\Scripts\python.exe scripts\validate_providers.py --provider mediapipe --task face --model models\face_landmarker.task --video data\videos\hand_gestures.mp4 --max-frames 12
.\.venv\Scripts\python.exe scripts\validate_providers.py --provider mediapipe --task objects --model models\efficientdet_lite0.tflite --video data\videos\hand_gestures.mp4 --max-frames 12
.\.venv-yolo\Scripts\python.exe scripts\validate_providers.py --provider ultralytics --task objects --model models-local\yolo26n.pt --video data\videos\hand_gestures.mp4 --max-frames 12
```

Validation commands:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m compileall universal_vision examples tests scripts
```

## Regression results and limitations

- Standard full suite in `.venv`: **342 passed, 6 skipped**. Skips were opt-in local-model smoke tests and Holistic/YOLO integration tests whose environment/model requirements were not configured in that run.
- Separate real-model MediaPipe smoke tests with the four existing local MediaPipe models enabled: **4 passed**.
- The main-environment YOLO integration test remains skipped because Ultralytics is intentionally absent there; `.venv-yolo` has no pytest. Actual YOLO video inference, public API processing, empty-frame handling, and stream reset were run directly in `.venv-yolo`.
- `compileall` for `universal_vision`, `examples`, `tests`, and `scripts`: passed.
- Editor diagnostics on the changed Python files: no errors.
- MediaPipe emitted non-fatal LiteRT alignment and landmark-projection warnings during inference; runs completed successfully.
- A combined full-suite run with all MediaPipe smoke-test environment variables enabled produced 345 passed, 1 failed, and 2 skipped. The failure was an existing test-order assumption: an integration test imports MediaPipe before a separate test asserts the runtime has not been imported. The four smoke tests pass when run separately; the standard full suite then passed with 342 passed and 6 skipped. No unrelated test isolation change was made.
- The validation script's elapsed time includes model initialization and preview/UI work and is not an end-to-end performance benchmark.
- Face-positive mapping, Holistic inference (no local bundle), and labelled accuracy remain unverified. No broad recognition-accuracy or production-readiness claim follows from these integration runs.

Validation logs and local media/model assets were not added to the repository.

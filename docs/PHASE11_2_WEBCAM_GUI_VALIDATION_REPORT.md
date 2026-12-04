# Phase 11.2 — Webcam and GUI Quick-Start Validation

**Overall result: PARTIAL**

**Validation date:** 2026-12-04

**Base commit tested:** `3209454eeb8c2e6c66bd530acad219cde83bab4b`

**Branch:** `main`

The Windows webcam, UVL public processing path, preview window, callbacks, and cleanup were exercised. One initial run produced sparse hand detections and real rule callbacks, but two later bounded runs—including a user-confirmed attempt to hold a hand in view—produced no detections. Because a controlled, repeatable 21-landmark hand result was not obtained, this is partial validation, not evidence of live hand-recognition accuracy.

## Environment and GUI

- OS: Microsoft Windows 11 Home Single Language, version `10.0.26300`, build `26300`.
- Main environment: Python `3.11.9`; MediaPipe `1.2.3`; OpenCV Python package `5.1.0.95` (`cv2.__version__ == 5.1.0`); UVL `0.1.0`.
- `cv2.getBuildInformation()` reports `GUI: WIN32UI`. PyQt5, PyQt6, PySide2, and PySide6 were not installed; the OpenCV build uses its Windows GUI backend and does not require Qt.
- OpenCV reported camera backend `MSMF` for index 0. A live `cv2.imshow()` preflight succeeded, so GUI availability was verified by execution, not inferred from import alone.

## Webcam and public API runs

Camera index 0 opened successfully. A no-storage preflight read 30 frames at 640 × 480, displayed a frame, and released the capture. The actual example uses `uv.create(...)` with an explicit hand-presence rule and local MediaPipe provider, `Vision.on(...)` for event delivery, and `Vision.preview(on_scene=...)` for per-frame standardized scenes and the annotated display.

| Bounded run | Frames processed | Frames with hand detections | Empty frames | Hand observations | Rule callbacks | Effective processing FPS | Dimensions |
|---|---:|---:|---:|---:|---:|---:|---|
| Initial, 12 seconds | 296 | 8 | 288 | 8 | 6 | 29.92 | 640 × 480 |
| Repeat, 10 seconds | 239 | 0 | 239 | 0 | 0 | 29.58 | 640 × 480 |
| User-confirmed hand-in-view attempt, 10 seconds | 236 | 0 | 236 | 0 | 0 | 29.90 | 640 × 480 |

During the initial run, callbacks were delivered from the inference path. A representative callback was:

```text
name=hand_detected
timestamp=9847.640
entity_ids=['mediapipe_hand_landmarker:frame-00000147:1']
rule_id=webcam_hand_presence
```

Six callbacks were observed in that run. The preview completed without a GUI error, and the per-frame scene callback counted both detection and empty frames. A reporting-throttle issue initially printed only periodic empty-frame messages even though the scene counters recorded eight positive frames. The example was corrected to report positive detections independently and retain the first standardized detection’s landmark count/topology, confidence fields, and bounding box in memory. The later runs had no detections, so those live landmark details could not be verified. No frames or recordings were saved.

The hand adapter does not provide a separate detection-confidence score: its standardized observation confidence is `null`; handedness confidence is a distinct value. The example reports unavailable confidence rather than estimating it. No confidence value was available from the controlled webcam runs.

## Stop, cleanup, and failure tests

The preview ended at its configured duration. The example also supports `q`, handles `KeyboardInterrupt`, and always calls `Vision.stop()`. `VisionEngine.close()` closes the source and detector; after the actual run, camera index 0 reopened and returned another 640 × 480 frame. No OpenCV preview window remained open.

Automated, hardware-independent coverage verifies:

- Camera-open failure and release of the failed capture.
- Camera reads returning no frame and camera disconnect during a public API run; disconnects surface as `CameraUnavailableError`, and the source is closed.
- Negative camera indices are rejected; a mocked unavailable index fails clearly.
- A missing hand-model path surfaces as `ModelUnavailableError`.
- An OpenCV display failure surfaces as `PreviewUnavailableError` instead of looking like a successful preview.
- The `q` quit path closes the source; repeated `stop()` is idempotent and starting a closed session fails clearly.

No CI test requires a physical webcam or GUI.

The manual runs used:

```powershell
.\.venv\Scripts\python.exe examples\webcam_quick_start.py --camera 0 --duration 12
.\.venv\Scripts\python.exe examples\webcam_quick_start.py --camera 0 --duration 10
.\.venv\Scripts\python.exe -m pytest -q -rs
.\.venv\Scripts\python.exe -m compileall universal_vision examples tests
```

## Phase 11.1 optional-model test issue

The prior failure was reproduced by running the full suite with `UVL_HAND_MODEL`, `UVL_FACE_MODEL`, `UVL_POSE_MODEL`, `UVL_OBJECT_MODEL`, and `UVL_YOLO_MODEL` set to the existing local assets. `test_perception.py`’s opt-in MediaPipe smoke tests import MediaPipe earlier in the shared pytest process; a later lazy-import test incorrectly assumed `mediapipe` would be absent from `sys.modules`. This was test-order/shared-process state, not environment-variable leakage or a provider defect.

The lazy-import assertion now runs in a fresh Python subprocess, where it verifies that importing UVL and constructing lazy backends does not import MediaPipe. The exact combined-model run then passed: **351 passed, 2 skipped**. The skips were Holistic (no bundle available) and YOLO (Ultralytics is intentionally absent from `.venv`). The standard suite passed **347 passed, 6 skipped**.

## Additional validation and limitations

- `compileall universal_vision examples tests`: passed.
- Editor diagnostics on changed Python files: no errors.
- Camera timestamps were strictly increasing through the actual UVL scene callback; effective FPS above is computed from those source timestamps.
- The initial sparse detections and callbacks were not reproduced in the two later runs. No claim is made that the controlled hand was successfully recognized, that detections were consecutive, or that its live 21-point landmarks were verified.
- The webcam quick-start uses the existing local model and does not download assets. It writes no webcam images or recordings.
- MediaPipe emitted non-fatal LiteRT alignment and landmark-projection warnings; inference and preview continued.

The new bounded example is [`examples/webcam_quick_start.py`](../examples/webcam_quick_start.py). Usage and behavior are documented in [`docs/quick-start.md`](quick-start.md) and [`docs/public-api.md`](public-api.md); see also [`examples/README.md`](../examples/README.md).

No model weights, webcam media, recordings, logs, credentials, or virtual-environment files were added to the repository.

# Phase 11.2.1 — Webcam Hand Detection Reliability Investigation

**Result: PARTIAL — webcam detection was not repeatable; the cause remains unisolated.**
**Validation date:** 2026-12-04
**Base commit tested:** `2c107c5cfca9f5d6d8f36b1e768cea02d85fe90c` (`main`)

## Environment and model

- Windows 11 Home Single Language, build 26300; Python 3.11.9.
- OpenCV 5.1.0 (`opencv-python` 5.1.0.95); MediaPipe 1.2.3.
- Existing model: `models/hand_landmarker.task`, 7,819,105 bytes,
  SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.
- The loaded UVL adapter was `MediaPipeHandLandmarker`; it initialized successfully
  with VIDEO mode, CPU delegate, maximum 4 hands, and all three thresholds at
  0.5 (detection, presence, and tracking). No model, dependency, or threshold
  was changed.

## Camera session results

In session 1 the operator confirmed the hand was visible, but there were no
detections. For sessions 2 and 3, the operator was asked to hold a well-lit,
centered, steady open palm in view. Session 2 produced two detections near its
end; session 3 produced none. The limited positive frames do not establish
repeatable live detection.

| Session | Duration limit | Frames | Frames with hand | Hand observations | Callbacks | Outcome |
|---|---:|---:|---:|---:|---:|---|
| 1 | 10 s | 237 | 0 | 0 | 0 | Camera and model ran; no detections |
| 2 | 10 s | 237 | 2 | 2 | 1 | Two detections in the final two frames |
| 3 | 10 s | 238 | 0 | 0 | 0 | Camera and model ran; no detections |

All three sessions opened camera 0 using MSMF at 640 × 480 and 30 FPS, with
3-channel BGR `uint8` frames. UVL applies no flip or rotation; the MediaPipe
preprocessor converts BGR to RGB. The model path, SHA-256, VIDEO mode, CPU
delegate, four-hand limit, and 0.5 detection/presence/tracking thresholds were
the same in each session. There were no camera read errors or inference
exceptions in any session.

Session 1 facts:

- Timestamp-derived rate was 30.03 FPS; interval range was 15–63 ms, mean
  33.30 ms. Mean frame intensity was 113.36 and mean intensity standard
  deviation was 61.49. Inference averaged 11.56 ms (p95 16.98 ms, maximum
  25.53 ms).

Session 2 facts:

- Timestamp-derived rate was 29.85 FPS; source timestamp intervals averaged
  33.5 ms (15–63 ms). Mean frame intensity was 111.30 and mean intensity
  standard deviation was 61.88. Mean frame-to-frame change on the diagnostic
  grayscale thumbnail was 1.37. The relative Laplacian-variance focus
  indicator averaged 943.36 (about 867 on the two detected frames); this metric
  has no absolute focus threshold.
- Inference averaged 11.34 ms (p95 17.63 ms, maximum 20.24 ms). Both detections
  had 21 valid normalized landmarks with `hand_21` topology and valid
  handedness confidence (approximately 0.879 and 0.955). Detector confidence
  is not provided by this adapter. Each box covered about 8.1% of the image.
  The one `hand_detected` callback was delivered through the UVL rule path.
- The two positive frames were frames 235 and 236 of 237. Thus, the camera
  path, standardized landmarks, and callback did work, but only briefly in
  this session.

Session 3 facts:

- Timestamp-derived rate was 29.92 FPS; source timestamp intervals averaged
  33.43 ms (15–63 ms). Mean frame intensity was 105.98 and mean intensity
  standard deviation was 60.87. Mean frame-to-frame change on the 64 × 48
  grayscale diagnostic thumbnail was 1.36; 118 of 237 intervals had zero
  thumbnail change. This indicates no measured change at the sampled
  resolution in those intervals, but does not prove that the full-resolution
  camera frames were duplicates or stale.
- The relative Laplacian-variance focus indicator averaged 859. Inference
  averaged 11.11 ms (p95 14.52 ms, maximum 31.22 ms). There were no detections,
  observations, callbacks, read errors, or inference errors.
- The diagnostic timer was set to 10 seconds; the measured call wall time was
  10.747 seconds including preview return and teardown. The timer invokes
  `Vision.stop`; the additional elapsed time is reported rather than treated
  as detector time.
- Camera property values were exposure `-6.0`, auto-exposure `0.0`, focus
  `-1.0`, and autofocus `-1.0` in sessions 2 and 3. The latter values may
  indicate unsupported properties; backend property values alone do not
  establish the actual lens/exposure state.

## Same-model video comparison

`data/videos/hand_gestures.mp4` was run through the same MediaPipe adapter,
model, thresholds, UVL public session (`uv.create` / `Vision.preview`), rule,
and callback path.

- Video properties: 2160 × 3840, 25 FPS, 256 source frames; FFmpeg backend.
- A bounded 10-second run processed 46 frames; all 46 contained a hand. All
  standardized outputs had 21 landmarks, `hand_21` topology, finite normalized
  x/y coordinates, and valid handedness confidence. Detector confidence is
  not supplied by this adapter (`null`). One `hand_detected` rule callback was
  delivered for the active hand-presence transition.
- A further 3-second diagnostic run processed 10 frames; all 10 had a hand,
  all standardized landmarks validated, and one callback was delivered.
  Detection boxes covered 2.46%–2.71% of the image area in those frames.
- In the 3-second run, inference averaged 50.12 ms (p95 and maximum 55.19 ms).
  The full-resolution video was CPU-intensive: the run processed about 2.90
  frames/second wall-clock while its media timestamps advanced at 25 FPS.
  This wall rate includes preview and diagnostic sampling; it is not a
  detector-only performance benchmark.
- A 3-second video replay with timestamps offset to camera-like monotonic time
  (first frame at 15497.562 seconds) processed 12/12 frames with hands,
  validated all standardized landmarks, and delivered one callback. The
  absolute timestamp origin therefore does not explain the camera's zero
  detections in this comparison.
- The preview drew the adapter’s actual landmarks/connections, not simulated
  points. The empty-hand status panel clears to a count of zero; it does not
  reuse landmarks from a prior scene.

The comparison confirms that this model, adapter, standardized Detection /
SceneState conversion, and event callback work on the existing video. Session
2 also confirms that webcam frames can produce valid hand landmarks and a rule
callback. However, the camera result was not repeatable across the three
sessions, and session 3's sampled frame-change metric cannot establish stale
frame reuse. The cause remains unknown; camera image content, capture behavior,
lighting/focus, and viewpoint remain possibilities, not findings.

One intermediate video diagnostic attempt stopped after five frames because
the diagnostic script incorrectly treated `BoundingBox` as having `width` and
`height` properties. The UVL bounds are represented by min/max endpoints. The
diagnostic calculation was corrected and the video comparison rerun
successfully; this was not a MediaPipe or UVL inference defect.

## Pipeline and public landmarks

- `OpenCVCameraSource` returns BGR frames with monotonic timestamps; it does
  not resize, rotate, or mirror the input. The video source uses media
  timestamps (falling back to FPS when needed).
- The hand adapter preprocesses input to RGB and calls `detect_for_video`.
  The running model initialized once per session; no inference exceptions
  occurred in the camera session or video comparisons.
- The adapter emits normalized landmarks and topology `hand_21` in a
  standardized `Detection`. UVL exposes those landmarks to application code
  through the `SceneState.observations` supplied to `Vision.preview(on_scene=...)`.
  Rule event callbacks contain event metadata and entity IDs; use the
  `on_scene` callback for the associated landmark data.
- Sessions 1 and 3 emitted no event because no hand entity was present. Session
  2 delivered one `hand_detected` event callback; the video comparisons also
  delivered callbacks.

## Changes and tests

- Added `scripts/validate_webcam_reliability.py`: bounded camera/video runs,
  JSON-lines frame and inference diagnostics to stdout, capture properties,
  timestamps, image intensity/contrast/change summaries, inference timing,
  landmark validation, callback counts, and end-of-session summaries. Image
  frames remain in memory; no screenshots, recordings, or diagnostic files
  are written. It drives the public `uv.create(..., manager=...)` session with
  the same MediaPipe adapter instance/configuration for both sources; direct
  manager registration is an advanced extension point, not a new stable API.
- The existing preview can show the current hand count, detection confidence
  where provided, handedness confidence, actual landmark skeleton, and FPS.
  The webcam quick-start enables that panel. Detection thresholds and
  recognition behavior are unchanged.
- Standard suite (prior run): **348 passed, 6 skipped**.
- Existing-local-model suite (prior run): **352 passed, 2 skipped**. Holistic had no
  explicitly supplied bundle; YOLO was skipped because Ultralytics is not
  installed in the main environment.
- `compileall universal_vision examples tests scripts`: passed after sessions 2
  and 3.
- The diagnostic run emits per-frame JSON lines to stdout and keeps only scalar
  summaries plus one reduced in-memory thumbnail for frame-change measurement.
  It reports zero-change thumbnail intervals; no frame or diagnostic file is
  written.
- Focused camera, adapter, public API, and visualization tests (prior run):
  **53 passed, 4 skipped**.
- Post-session `pytest tests\test_perception.py tests\test_preview_visualization.py`:
  **26 passed, 4 skipped**.
- The report's local Markdown link was validated; `git diff --check` passed
  after the final report edit.
- Changes remain uncommitted pending review. Hosted CI has not been run for
  this worktree.

## Remaining work

The requested three sessions are complete, but only two frames in one session
contained detections, both at the end of that run. Live landmarks were valid
for those frames and one callback was delivered; session 3 had no detections.
The same model and adapter detected hands in all 46 frames of the existing
video comparison. No definitive root cause or webcam reliability claim is
justified. Phase 11.2 remains **PARTIAL**.

Diagnostic commands and their constraints are documented in
[`docs/quick-start.md`](quick-start.md).

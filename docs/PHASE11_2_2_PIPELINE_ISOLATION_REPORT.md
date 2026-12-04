# Phase 11.2.2 — Camera-to-MediaPipe Pipeline Isolation

**Result: PARTIAL — no UVL layer loss was found in the controlled run; the
historical intermittent camera result remains unexplained.**

**Validation date:** 2026-12-05

**Baseline commit:** `2c107c5cfca9f5d6d8f36b1e768cea02d85fe90c`

## Environment and model

- Windows 11 Home Single Language, build 26300; Python 3.11.9.
- OpenCV 5.1.0; MediaPipe 1.2.3.
- Existing model: `models/hand_landmarker.task`, 7,819,105 bytes,
  SHA-256 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.
- Direct MediaPipe and UVL used VIDEO mode, CPU delegate, four hands, and
  detection, presence, and tracking confidence thresholds of 0.5. No model,
  dependency, or threshold was changed.
- MediaPipe Tasks documents VIDEO calls as requiring integer millisecond
  timestamps that increase strictly. Images passed as `ImageFormat.SRGB` use
  three-channel RGB data.

## Same-frame method

The bounded camera capture used `OpenCVCameraSource` on camera 0. It copied
captured BGR frames into memory, closed the camera, and then ran each same
`Frame` through:

1. Direct installed MediaPipe Tasks `HandLandmarker.detect_for_video`.
2. `MediaPipeHandLandmarker.process_frame`.
3. `uv.create(..., manager=...)` and public `Vision.start`, with a developer
   callback registered through `Vision.on`. A small diagnostic
   `PerceptionManager` subclass recorded the resulting `SceneState`; no public
   API was added.

The direct path converted BGR to RGB and created an SRGB `mp.Image`. A wrapper
around the adapter's existing task recorded the actual `mp.Image` pixel array
and timestamp it received. The two RGB arrays were compared in memory by
shape, dtype, SHA-256, and pixel difference. The public path consumed the same
captured `Frame` objects. No images, screenshots, recordings, or diagnostic
files were written.

Camera-source timestamps remained unchanged in the `Frame`. Because the
MediaPipe API needs increasing integer milliseconds, the direct diagnostic and
UVL adapter now use the same mapping: preserve rounded source milliseconds when
increasing; otherwise advance the task timestamp by 1 ms. The adapter still
rejects source timestamps that are not strictly increasing in seconds.

## Camera configuration and image data

- Camera 0 opened with the MSMF backend. The capture preview worked and the
  camera was released after capture.
- The final bounded capture took 9.89 seconds and read 240 frames. OpenCV
  reported 640 × 480 at 30 FPS; source timestamp intervals averaged 33.276 ms
  (minimum 0.001 ms, maximum 79 ms).
- Capture properties were reported verbatim: FourCC numeric value `22`
  (non-printable; codec text not identified), auto-exposure `0.0`, exposure
  `-6.0`, autofocus `-1.0`, focus `-1.0`, and gain `1.0`. Zero and negative
  values are backend-specific; they are not treated as proof that a property
  is supported or unsupported. No camera properties were changed.
- All frames were 640 × 480, three-channel BGR `uint8`. UVL and the diagnostic
  apply no rotation or mirroring. Mean per-frame brightness was 114.13
  (frame-mean range 112.45–119.08); mean channel standard deviation was 62.80.
  The mean variance-of-Laplacian focus indicator on a 64 × 48 grayscale
  thumbnail was 996.99. This is a relative indicator, not an absolute focus
  assessment.
- 120 of 239 adjacent frame pairs had identical full-resolution pixel hashes.
  The images were not retained. The duplicate count and very short timestamp
  intervals are consistent with repeated/buffered camera frames, but do not
  identify whether the camera, driver, or backend caused them.

## Final camera comparison

| Path | Frames processed | Frames with hands | Scene/callback result |
|---|---:|---:|---|
| Direct MediaPipe | 240 | 205 | 21-point hands in positive frames |
| UVL adapter | 240 | 205 | Counts and landmarks match direct |
| UVL public pipeline | 240 | 205 | SceneState counts match adapter; one callback |

- Detection counts agreed on all 240 frames. All 240 direct/adapter RGB arrays
  were pixel-identical (same shape and dtype; zero differing channel values).
- On all 205 positive frames, the direct result, standardized UVL `Detection`,
  and `SceneState` observation had 21 valid normalized landmarks with
  `hand_21` topology. Corresponding coordinates matched exactly (maximum
  absolute difference 0.0 in both comparisons). Detector confidence is not
  provided by this adapter.
- The remaining 35 frames were empty in all three paths: those misses were
  already present in direct MediaPipe output, not lost during UVL conversion,
  scene assembly, rules, or event delivery.
- The rule callback arrived once: `hand_detected`, rule ID
  `phase11_2_2_hand_presence`, entity ID
  `mediapipe_hand_landmarker:frame-00000035:1`. Callback errors and dropped
  events were zero.
- No camera read or inference errors occurred. The preview reported no GUI
  error, and the camera resource was released.
- Per-frame wall times were measured for direct `detect_for_video`, adapter
  `process_frame`, and public scene processing. The JSON-lines output was not
  retained, so exact per-path latency aggregates are unavailable and no
  numerical latency claim is made here.

The direct and adapter calls used the same MediaPipe timestamp for every frame.
71 of the 240 frames needed a 1–2 ms collision adjustment after rounding the
strictly increasing source timestamp to milliseconds. The source timestamps
themselves were not modified.

## Timestamp defect and fix

An initial diagnostic run without collision handling captured 240 frames in
9.53 seconds, then stopped at frame 6 because two strictly increasing source
timestamps both rounded to `16568500` ms. This prevented a complete
same-frame comparison. A subsequent diagnostic-only timestamp-rebased run
completed, but was superseded because it changed the `Frame.timestamp` values.

The reproduced edge case was in the shared MediaPipe Tasks adapter: it rounded
timestamps to milliseconds and rejected collisions even when the source
timestamps were strictly increasing at sub-millisecond precision. The adapter
now advances only the MediaPipe timestamp to the next integer millisecond for
such collisions, while continuing to reject equal or decreasing source
timestamps. A focused regression test covers both the collision and
non-increasing-source cases. This fix preserves the detector configuration and
does not explain the earlier 2/712 camera result by itself.

## Positive video control

The existing `data/videos/hand_gestures.mp4` control processed 12 identical
frames through all three paths:

- Direct MediaPipe, adapter, and public pipeline each detected a hand in 12/12
  frames.
- All RGB arrays matched exactly; all 12 sets of direct-to-adapter and
  adapter-to-SceneState landmarks matched exactly.
- One `hand_detected` callback arrived; there were no callback errors or
  dropped events. No timestamp collision adjustment was needed.

The video source reported FFmpeg, H.264, 2160 × 3840 at 25 FPS. This confirms
the diagnostic and the three processing paths are functioning on the known
positive control.

## Findings and remaining unknowns

In the final camera run, no detection was lost between camera-frame
representation, RGB preprocessing, direct MediaPipe inference, the UVL
adapter, SceneState, or the rule callback. For the 35 empty frames, direct
MediaPipe itself returned no hand.

The underlying reason for those direct-inference misses is not established.
The 120 identical adjacent camera frames and timestamp bursts are measurable
camera-input characteristics, not proof of the cause. The earlier sessions
produced only 2/712 positive frames, while this controlled run produced
205/240; that historical variability remains unexplained. No general webcam
reliability or recognition-accuracy claim is made. Phase 11.2.2 remains
**PARTIAL**.

## Validation

- Focused diagnostic, adapter, camera-source, and preview tests:
  **33 passed, 4 skipped**.
- Full standard suite: **355 passed, 6 skipped**.
- Full suite with existing local hand, face, pose, and object models enabled:
  **359 passed, 2 skipped**.
- `compileall`, local Markdown links, and `git diff --check` passed after the
  report was added.
- Changes remain uncommitted; hosted CI and remote branch synchronization have
  not been run.

Diagnostic usage is documented in [the quick start](quick-start.md).

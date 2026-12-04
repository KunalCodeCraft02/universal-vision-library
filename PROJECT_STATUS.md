# Universal Vision Library - Project Status

## Phase 11.0 V1 developer-preview readiness (2026-12-04)

The pre-remediation audit and local readiness checks are complete; the
project's recognition behavior, public exports, version, Python minimum, and
AGPL-3.0-only license were not changed. The `dev` extra now includes NumPy and
build tooling, packaging uses SPDX license metadata and includes third-party
notices, and `MANIFEST.in` governs source-distribution contents. Added a
Windows/Ubuntu Python 3.11-3.14 CI matrix, installation/troubleshooting/
development guides, a local-video hand quick start, and public-versus-advanced
API guidance. See the [baseline audit](docs/V1_AUDIT_REPORT.md).

Local verification on Windows/Python 3.11.9: **339 passed, 6 skipped**; all
skips require optional local MediaPipe/YOLO model assets. `compileall`, quick
start CLI/config smoke checks, Markdown-link checks, isolated core wheel and
editable installs, `.[dev]` dependency installation, and source/wheel content
inspection passed. The distributions contain the license and third-party
notices and exclude models, data, tests, and validation videos/logs.

### Phase 11.0.1 hosted CI confirmation (2026-12-04)

Hosted CI completed successfully on 2026-12-04 for commit
[`854779f`](https://github.com/KunalCodeCraft02/universal-vision-library/commit/854779fc36e75a58397e35564f194b29a22f37a2):
all eight Python 3.11-3.14 Windows/Linux matrix jobs passed, as did the source
and wheel distribution build ([workflow run](https://github.com/KunalCodeCraft02/universal-vision-library/actions/runs/47375690988)).
CI does not download model assets, so optional native model/provider
integrations were not validated. Real-world accuracy, GUI/webcam quick-start
validation, end-to-end performance benchmarking, and formal release approval
remain outstanding. The workflow logs also report Node.js runtime deprecation
warnings; the investigation and follow-up are documented in the
[V1 release-readiness evidence](docs/V1_RELEASE_READINESS_REPORT.md).

## Phase 10.6 temporal hand motion

Implemented an opt-in provider-independent `WAVING` recognizer, `hands.temporal_motion` capability, `HAND_MOTION_IS` rule and immutable lifecycle events. Deterministic synthetic tests are present. Labeled real-video waving accuracy remains unevaluated; repository gesture clips are static pose examples and are not labeled waving data.

### Phase 10.6.1 local-video validation (2026-12-04)

Ran the example with the existing `models/hand_landmarker.task` on every MP4 in
`data/videos/`. None is labeled waving footage. All seven streams had zero
direction reversals and no `WAVING_STARTED` or `WAVING_ENDED` events. Two
gesture transitions exceeded the 0.5-palm-width excursion threshold, but neither
reversed direction; these are not waving positives.

| Clip | Frames / source FPS | Hand observations / no-hand frames | Peak amplitude (palm widths) | Median palm span (px) | Runtime / effective FPS |
|---|---:|---:|---:|---:|---:|
| `hand_open.mp4` | 247 / 30 | 247 / 0 | 0.357 | 858.8 | 22.053 s / 11.20 |
| `hand_fist.mp4` | 472 / 25 | 402 / 70 | 0.455 | 627.1 | 39.603 s / 11.92 |
| `hand_peace.mp4` | 192 / 25 | 192 / 0 | 0.399 | 190.3 | 9.879 s / 19.44 |
| `hand_index.mp4` | 179 / 25 | 179 / 0 | 0.945 | 334.1 | 15.378 s / 11.64 |
| `hand_three.mp4` | 240 / 23.976 | 240 / 0 | 0.199 | 575.3 | 20.470 s / 11.72 |
| `hand_gestures.mp4` | 256 / 25 | 256 / 0 | 0.754 | 324.9 | 22.826 s / 11.22 |
| `video2.mp4` | 192 / 25 | 192 / 0 | 0.399 | 190.3 | 9.587 s / 20.03 |

Each clip retained one tracking ID and one handedness label; no observation was
`UNKNOWN`. `hand_fist` had no detected hand in frames 1-24 and 427-472; the
tracked hand disappeared at 17.04 s. The other clips emitted
`WAVING_INTERRUPTED` at stream termination while their final state was `IDLE`;
that event does not imply a wave had started. `video2.mp4` is byte-identical to
`hand_peace.mp4`. The JSONL snapshots do not serialize raw palm span; the table's
median pixel spans were reconstructed from the logged anchor range and
normalized amplitude. This is diagnostic evidence, not a labeled accuracy test.

The run exposed and corrected an example-only callback mismatch: `Vision.on`
delivers `VisionEvent` wrappers, while the example had treated them as raw
`HandMotionEvent` instances. A one-frame CLI smoke test then printed the
interruption event without callback errors. The recognizer algorithm and
thresholds were not changed. Outputs are saved as
`data/videos/*.temporal-motion-phase10_6_1.jsonl`.

### Phase 10.6.2 positive licensed-video validation

The local Pixabay clip (present before this phase) and Wikimedia Commons
`HandWaveExample.webm` were inspected and processed with default thresholds.
Visual inspection found repeated waving at approximately 1.2–3.6 s in the
Pixabay clip and throughout the 5.2 s Commons clip. In the initial run, UVL
emitted two `WAVING_STARTED` events on separate Pixabay tracking IDs within the
same visual sequence, and two starts on two Commons tracks. No `WAVING_ENDED`
event was observed: the Commons wave continues to EOF and the Pixabay hand
tracks disappeared before a reliable inactivity interval. Both samples have
tracker/detection limitations; this is positive evidence, not an accuracy
estimate.

The raw initial logs contained 44 Pixabay and two Commons
`WAVING_INTERRUPTED` events while the track was IDLE. Based on this reproduced
noise, interruption dispatch now requires an actual motion candidate or a
confirmed wave; candidate interruption payloads include their candidate start
time. New regression tests cover idle disappearance/finish, candidate
interruption and confirmed-wave interruption. Follow-up inference logs and the
asset/license provenance manifest are local under
`data/external_validation/waving/`; those videos are not part of the UVL
software license and must not be committed or redistributed.
Final verification: focused suites **171 passed, 4 skipped**; full suite
**332 passed, 6 skipped**; `compileall` passed. See the
[Phase 10.6.2 validation report](data/external_validation/waving/VALIDATION_REPORT.md)
and [asset manifest](data/external_validation/waving/ASSET_MANIFEST.md).

### Phase 10.6.3 lifecycle validation

Synthetic lifecycle tests exposed two defects. A normal `WAVING_ENDED` left the
old candidate timestamp on its track, allowing a later finish/reset to emit an
invalid `WAVING_INTERRUPTED` for the already completed activation; normal end
now clears that timestamp. `PerceptionManager.reset_stream()` also discarded
recognizer interruption events even though the public API expected them for
callback dispatch; it now returns the combined temporal events. Start/end
thresholds and recognition behavior were not changed. The `COLLECTING_MOTION`
result state now begins as soon as a candidate is established, including
before its first reversal, so it agrees with candidate interruption semantics.

The corrected Pixabay JSONL shows the first confirmed track from 1.72–2.68 s,
interrupted at 2.72 s, and the next track from 2.84–3.52 s, interrupted at
3.56 s. Contact-sheet inspection shows the same visible person and waving hand
continuing across this gap, making tracker fragmentation a plausible
explanation; UVL cannot establish physical identity across these IDs. The two
Commons wave tracks are independent recognizer states; all four tracking IDs
remain separate, and the two confirmed tracks are interrupted at EOF. Neither
video contains a confirmed-wave-to-reliable-inactivity transition, so real
`WAVING_ENDED` remains unverified. Synthetic tests validate its timestamp,
duration, one-shot behavior, and cleanup. Full results and JSONL event audit:
[Phase 10.6.3 lifecycle report](data/external_validation/waving/PHASE10_6_3_LIFECYCLE_REPORT.md).
Final verification: focused recognition, perception, tracking, rule, and API
suite **239 passed, 5 skipped**; full suite **339 passed, 6 skipped**;
`compileall` passed.

**Overall:** Phases 1-7 and 9 implemented; Phases 10.1-10.3 include deterministic finger, static hand-pose, and raised-hand recognition with synthetic coverage. Local SmolLM2 inference and instruction-compiler benchmarking have saved local-run evidence; physical webcam and Ultralytics native-model integration remain unverified. The configured package proxy refused dependency resolution, so Ultralytics/PyTorch were not installed in the isolated environment and no model weights were downloaded.

## Implemented

- Phase 5 provider-agnostic factory registration: backends declare capabilities and provider metadata before lazy construction; custom `PerceptionManager` injection is supported through `uv.create(..., manager=...)`. Built-in MediaPipe backend construction is lazy and remains the default, with legacy modules/model paths/delegate settings retained. Custom providers register explicit Python factories and typed capability metadata; serialized config does not accept import paths.
- Phase 9 optional Ultralytics YOLO object provider: `yolo` extra pins Ultralytics 8.4.220, PyTorch 2.15.0, and torchvision 0.29.2; YOLO26n local checkpoint selection is explicit, CPU is the default device, CUDA selection is explicit, and tracking is opt-in. Fake-provider tests cover normalized boxes, class/confidence metadata, filtering, capability selection, native IDs, per-stream state and reset. The native package stack and real checkpoint inference have not been tested here; see `docs/ultralytics-provider.md`.
- Project-authored code is licensed AGPL-3.0. The official license text is at root `LICENSE`; third-party and model notices are in `THIRD_PARTY_NOTICES.md`. The YOLO26n upstream release does not publish a checkpoint SHA-256 in the reviewed release metadata; the adapter can enforce a user-supplied local SHA-256.
- Phase 6 optional `MediaPipeHolisticBackend`: one local bundle path, VIDEO mode and strictly increasing millisecond timestamps; separate body, face, explicit left-hand and right-hand detections; normalized image landmarks and optional raw face blendshape scores. World-meter landmarks, emotion/eye-state/gesture interpretation, object detection, identity recognition and multi-person inference are not claimed. Holistic can be selected as one provider to cover face, hands and body; individual adapters remain available. Installed MediaPipe 1.2.3 exposed the required Python APIs; optional `holistic` extra specifies `mediapipe>=0.10.33`, and runtime checks fail with a missing-API message without auto-upgrading.
- Phase 7 topology-aware unified preview: scene observations retain optional landmark topology IDs; registered hand_21/pose_33 connections draw without guessing unknown mappings. Preview renders on a copy in original image coordinates, then aspect-fits and letterboxes to 1280x720 by default. Face landmark point rendering is separately opt-in; preview overlay errors fall back to the source frame without interrupting inference or changing rule evaluation.

- Pydantic scene contracts for entities, observations, normalized bounding boxes/landmarks, relationships, and scene snapshots.
- Deterministic declarative rule engine with typed AST, explicit condition registry, nested logic, and temporal state.
- Phase 2 rule engine supports every declared predicate/logical/temporal operator over standardized fake scene snapshots; temporal state is isolated by `stream_id`, can be reset per rule/scope/stream, and optionally resets after a configured finite timestamp gap.
- Common detector interface: `initialize`, `detect`, `process_frame`, `get_capabilities`, `close`.
- Lazy MediaPipe Tasks adapters for hand, face, pose, and object detection. They accept model paths and do not download weights.
- Optional OpenCV camera, video file, and single-image sources; RGB/BGR/gray preprocessing and optional resizing.
- Explicit detector selection and same-frame multi-module execution in `PerceptionManager`.
- Scene normalization with unique per-frame entity IDs, per-source IoU tracking identities, model confidence/scores without conflating classification and detection confidence, bounded normalized boxes/landmarks, model attributes, and strict timestamp handling.
- Model setup and license notes in `models/README.md`; integration tests use environment-configured local model paths.
- Phase 4 loopback-only llama.cpp provider, constrained JSON request, versioned system prompt, strict Pydantic contract, capability/semantic validation, deterministic unsupported/clarification handling, and typed rule compilation.
- 100-item natural-language evaluation dataset and local evaluation script; mock provider-backed parser tests.
- Local compiler diagnostics retain raw model output and stage-specific errors in `data/instruction_eval_diagnostics.jsonl`; generated model metadata arrays are now derived and validated locally from the rule AST/request.
- Phase 4.1 semantic intent enforcement preserves requested SEQUENCE order, uses a dedicated `TRACKED_ENTITY_PRESENT` predicate tied to available track IDs, emits explicit object class comparisons, distinguishes conjunctive `ALL` classes from disjunctive `ANY` classes, retains every named entity in compound detections (including three-entity requests), and clarifies missing or invalid region coordinates. Unsupported gesture and interaction features remain rejected.
- Separate 23-case paraphrase regression dataset at `data/instruction_semantic_regressions.jsonl`, exercised by `tests/test_instruction_semantic_regressions.py`. It covers sequence direction, hand/face/person/object tracking, left/right identity, AND/OR object classes, three-entity combinations, region clarification, and strict unsupported rejection.
- Llama.cpp response format/build/template verified against the local server. The constrained response schema narrows condition shapes per instruction; 192-token deterministic decoding, prompt examples, and expanded unsupported/clarification preflight checks are in place.
- Phase 5 `VisionEngine` composes compilation, minimal feature-based detector selection, standardized scenes, rule/temporal evaluation, and rising-transition event delivery.
- Bounded background callback worker, configurable processing rate, stale-frame rejection, recoverable camera/inference loop errors, and resource shutdown.
- Webcam integration example using local llama.cpp, OpenCV, and MediaPipe adapters; the example is documented but has not been run with real camera/model assets.
- Phase 6 public API: `uv.create`, `Camera`, `Video`, `Image`, session lifecycle, event decorators/routing, preview, explanation, explicit rules, and JSON configuration save/load.
- Strict public `VisionConfig`, CPU/GPU MediaPipe delegate selection, module selection, and user-facing exceptions that avoid exposing internal errors.
- Six runnable workflow examples covering natural language, explicit rules, camera, video, image preview, configuration, and multiple modules.
- Optional Phase 7 diagnostics expose camera/detector status, entity IDs, labels, confidence, observation attributes, rule condition results, temporal hold progress, event history, FPS, and per-frame processing latency.
- Optional OpenCV visualization draws normalized boxes, IDs/confidence, and landmarks on copied frames. A bounded newest-frame worker keeps visualization and callback delays out of the processing loop; visualization failures are logged without stopping detection.
- CPU overlay benchmark harness: `python scripts/benchmark_debug_cpu.py --iterations 500` (requires optional OpenCV and NumPy dependencies).
- Local CPU benchmark run (640x480, 100 warmed iterations): mean 0.348 ms, p50 0.344 ms, p95 0.395 ms per overlay; this measures synthetic overlay rendering only, not detector inference.
## Verification

Phase 6 workspace verification under Python 3.11.9, Pydantic 2.13.5, pytest 9.2.0 and MediaPipe 1.2.3: **139 passed, 5 skipped**. The Phase 6 deterministic fake-runtime suite passed; the optional real Holistic model test skipped because `UVL_HOLISTIC_MODEL` was not configured. No real model inference was measured.

Phase 7 focused preview/perception/API verification: **40 passed, 4 skipped**. Full suite: **149 passed, 5 skipped**. Tests cover landscape, portrait and square fitting, letterbox padding, transformed box/landmark alignment, source immutability, hand/body skeleton connections, unknown topology safety, optional upstream face tessellation, overlay failure isolation, and unchanged rule results. No camera display was exercised in this run.

Phase 9 baseline before changes: **149 passed, 5 skipped** under Python 3.11.9. Final focused adapter, MediaPipe, registry, API, compiler, and rule verification: **117 passed, 6 skipped**. Final full suite: **163 passed, 6 skipped**. Phase 9 adds 15 test cases (14 passed and one optional real-model test skipped); all five pre-existing skips remain. The optional real YOLO integration test skips unless `UVL_YOLO_MODEL` points to a local checkpoint and the optional runtime is installed. The real-model test, PyTorch installation, and CPU/GPU integration were not exercised because the configured package proxy refused connections.

The uploaded archive records an earlier Windows/Python 3.11.9 run of **99 passed, 4 skipped**. After adding the independent semantic regression dataset and the final compound-entity/class handling checks, this workspace ran the full suite under Python 3.13.5, Pydantic 2.13.5, and pytest 9.0.2: **124 passed, 4 skipped**. The dedicated semantic regression set passed **23/23**; two additional benchmark-metric tests verify the JSON-validity scope and module/compile denominators. Four real MediaPipe model smoke tests were skipped because model environment paths were not configured in this workspace. A fresh live-model benchmark could not run because the GGUF is not included in the archive; the Phase 4.1 benchmark figures below are from the saved local diagnostic report.


## Phase 4 evaluation

- Dataset: `data/instruction_eval.jsonl`, 100 instructions across hands, face, body, objects/regions, unsupported relationships, and temporal sequences. Generator: `scripts/generate_instruction_dataset.py`.
- Evaluation command: `python scripts/evaluate_instruction_compiler.py`. It reports `model_response_valid_json_rate`, semantic interpretation, unsupported detection precision/recall, module selection, and rule compilation with explicit metric numerators and denominators. The ambiguous `valid_json_rate` alias was removed. Preflight decisions without model responses do not enter the JSON-validity denominator.
- Historical pre-Phase-4 recovery baseline: the old 0.44 JSON ratio counted 100 instructions including 15 no-model preflight outcomes; the comparable model-response rate was 44/85 = 0.5176. This older baseline is distinct from the immediate Phase 4.1 before/after comparison below.
- Phase 4.1 comparison uses `data/instruction_eval_diagnostics.jsonl` as the pre-change report and `data/instruction_eval_diagnostics_phase4_1.jsonl` as the saved improved report, both on the same 100-item dataset and local SmolLM2/llama.cpp configuration:

  | Metric | Before Phase 4.1 | Saved Phase 4.1 run |
  |---|---:|---:|
  | Model-response valid JSON | 1.00 (60/60) | 1.00 (60/60) |
  | Semantic interpretation accuracy | 0.86 (86/100) | 0.96 (96/100) |
  | Unsupported precision / recall | 1.00 / 1.00 | 1.00 / 1.00 |
  | Module selection accuracy | 0.9667 (58/60) | 1.00 (60/60) |
  | Rule compilation success | 1.00 (60/60) | 1.00 (60/60) |
  | Errors | 0 | 0 |

- Saved Phase 4.1 run used SmolLM2-135M-Instruct-Q3_K_M.gguf and llama.cpp build `b12919-92f76e5c5`: dispositions ready 60, clarification 5, unsupported 35, errors 0. This is prior live-run evidence; it was not repeated from the uploaded archive because the GGUF is intentionally not bundled.
- `python scripts/replay_instruction_compiler_diagnostics.py` replays the 60 archived raw model responses through the current deterministic parser without making new model calls. The replay completed all 100 dataset entries and reproduced 96/100 semantic interpretations, 60/60 module selections and compilations, 60/60 valid model responses, 35/35 unsupported precision/recall, and 0 errors. Its per-item output is `data/instruction_eval_diagnostics_phase4_1_replayed.jsonl`; this is an offline parser replay, not a fresh LLM benchmark.
- Four checked-in exact-feature labels remain inconsistent with explicit instructions: left/right hand tracking omits handedness; visible-body detection is labeled as landmarks; tracking pose landmarks omits tracking; generic objects entering a region is labeled as class classification. The compiler retains these explicit semantics; the diagnostic file reports expected and actual features for audit.
- The historical initial Phase 4 compiler baseline's 42 errors were 41 JSON decode failures after `finish_reason="length"` at 768 tokens and one Pydantic duplicate-module validation error. Full per-instruction baseline and final raw diagnostics are retained as `data/diagnostics_before.jsonl` and `data/instruction_eval_diagnostics.jsonl`.

## Phase 10.1.2 ? hand finger recognition diagnosis

- Inspected the recognizer, validation logger, scene contracts, MediaPipe Tasks and Holistic landmark conversion, preview topology, and hand feature tests. The declared `hand_21` index/name mapping and normalized image x/y conversion agree across both adapters. Image-normalized x/y are not combined with MediaPipe z or world-meter landmarks.
- Measured the three existing video JSONL files and inspected representative video frames. `hand_open` is a strongly oblique/partly occluded view; `hand_fist` contains fist ? open hand ? fist phases; `hand_peace` transitions from folded fingers to a sustained peace sign at frame 22. Full compressed frame-by-frame state-vector runs and counts are recorded in `docs/hand-finger-recognition.md`.
- All logged observations retain one `track-00000001` ID per clip. This verifies the logged UVL association ID only, not MediaPipe's internal tracker identity. The state JSONL omits landmarks, angles, geometry reasons, and point visibility/confidence; therefore specific UNKNOWN causes and orientation correlations cannot be measured from it.
- No coordinate or topology defect was established. Thresholds and recognition logic were not changed. The MediaPipe `NORM_RECT` warning could not be reproduced or found in captured logs; no local hand `.task` asset was available. No fabricated confidence values were added.
- Real-video recognition remains unvalidated for accuracy. Diagnostic reruns require a compatible local model and a capture format retaining geometry measurements. See `docs/hand-finger-recognition.md`.
- Verification for Phase 10.1.2: focused hand-feature, hand-validation, perception, scene-contract, and rule suites: **74 passed, 4 skipped**. Full pytest suite: **198 passed, 6 skipped**. The skips are optional integrations; no real MediaPipe hand model inference ran.

## Phase 10.1.3 ? optional per-finger geometry diagnostics

- Added diagnostics disabled by default. When enabled they report per-finger landmark validity/indexes, supplied coordinates and quality fields, angles/distances/ratios, active thresholds, geometry quality, and determinable typed UNKNOWN reasons. A separate diagnostics JSONL is available through `--diagnostics-jsonl`; state decisions are unchanged.
- Scene landmarks now preserve provider-supplied visibility and presence. The MediaPipe hand model provides no landmark confidence, visibility, or presence, so those values remain absent. No certainty is fabricated.
- Used the existing `models/hand_landmarker.task` with MediaPipe 1.2.3 on the supplied videos. Reports: `data/videos/hand_open.geometry-diagnostics.jsonl` (247 frames/247 hands), `hand_fist.geometry-diagnostics.jsonl` (472/402), and `hand_peace.geometry-diagnostics.jsonl` (192/192). All recorded UNKNOWNs had valid relevant landmarks and calculable angles; every reason was `AMBIGUOUS_GEOMETRY`. Full measured results are in `docs/hand-finger-recognition.md`.
- Thumb UNKNOWNs: fist 3/402, open 0/247, peace 175/192, with valid landmarks/angles in peace. The open clip?s persistent non-thumb UNKNOWN results occur in a visibly oblique view; this is consistent with, but does not quantitatively prove, orientation sensitivity.
- Reproduced MediaPipe warning: `Using NORM_RECT without IMAGE_DIMENSIONS is only supported for the square ROI...`. No causal link to UNKNOWN states was established. Source clips are 16:9 and the existing normalized x/y geometry is not pixel-aspect corrected. Classifier thresholds and decisions were not changed.
- Diagnostics regression tests cover disabled/enabled state equivalence, landmark coordinate and coordinate-space preservation, missing/degenerate reasons, absent confidence, JSONL validity, hand independence, and tracking IDs. Focused suites: **80 passed, 4 skipped**. Full pytest: **204 passed, 6 skipped**.

## Phase 10.1.4 — aspect-ratio-corrected hand geometry

- Corrected the confirmed anisotropic normalized-x/y geometry defect. The original Frame dimensions now reach the provider-independent recognizer, which converts x/y once into source-pixel geometry and leaves normalized scene landmarks, preview coordinates, and z unchanged. Missing or invalid dimensions yield `UNKNOWN` with an explicit unsupported-dimensions reason. No state thresholds or temporal behavior changed.
- Added synthetic regression coverage for square, landscape, portrait, and 4:3 image dimensions; rotations and scale; equivalent angles, ratios, and states; missing/invalid dimensions; and thumb extension, folding, occlusion, orientation, handedness, and aspect ratios.
- Re-ran all three local videos with the existing model. New diagnostics and state output are in `data/videos/*phase10_1_4.jsonl`; machine-readable before/after measures are in `data/videos/hand-geometry-before-after-phase10_1_4.json`. Open-hand index UNKNOWN decreased 85.83% -> 2.02% and pinky 44.94% -> 0.40%; middle and ring remain 62.35% and 56.68% UNKNOWN. Peace thumb UNKNOWN remained high (91.15% -> 94.79%). These are recognition distributions, not accuracy estimates. See the detailed table in `docs/hand-finger-recognition.md`.
- All new real-video geometry records had valid geometry; remaining UNKNOWNs had calculable angles. One UVL tracking ID persisted per clip. MediaPipe's NORM_RECT warning reproduced despite source dimensions being passed to `mp.Image`; no causal link to UNKNOWN outcomes was established.
- End-to-end inference/scene/logging measured 14.29 fps open, 16.01 fps fist, and 34.60 fps peace on this run. No equivalent baseline end-to-end timing exists, so this is not a before/after throughput claim. Recognition thresholds were unchanged; no temporal smoothing or Phase 10.2 gestures were added.
- Verification: focused hand-feature, hand-validation, perception, scene-contract, and rule suites: **98 passed, 4 skipped**. Full pytest suite: **222 passed, 6 skipped**. The 6 full-suite skips are optional integrations.

## Phase 10.2 — deterministic static hand gestures

- Added provider-independent `HandGestureRecognizer` over the existing `HandFeatureRecognitionResult`; per-hand results are typed and immutable, preserve entity/tracking/stream IDs and handedness, record source metadata, and distinguish MATCH, NO_MATCH, and UNKNOWN with matched/unmet conditions.
- Added `PEACE_SIGN` (thumb explicitly ignored), `POINTING` (thumb explicitly ignored), and `OPEN_PALM` (all five fingers required). Missing/UNKNOWN required features never match. Closed fist and pinch remain unimplemented and are not advertised.
- Reused strict `GESTURE_IS` rules; only the three supported hand labels validate and evaluate through explicit MATCH results. Added opt-in `hand_static_gestures` config and `hands.static_gestures` capability. The natural-language parser routes supported labels through its existing validated JSON AST and rejects unsupported fist/pinch requests.
- Extended the existing fitted validation panel and added optional `--gesture-jsonl` output without changing finger-state logging. Multiple hands are evaluated independently; tracking IDs are passed through without fabrication.
- Added 24 synthetic gesture tests covering supported/unsupported patterns, UNKNOWN handling, per-hand independence, identities, stream scope, rules, natural-language capability checks, opt-in API configuration, and JSONL output. Focused hand, perception, scene, rule, compiler, public API, and preview suites: **193 passed, 4 skipped**. Full pytest suite: **247 passed, 6 skipped**. No labelled-video gesture evaluation was run, so no real-world accuracy is claimed. See `docs/static-hand-gestures.md`.

## Phase 10.3 — deterministic raised-hand recognition

- Added provider-independent `RaisedHandRecognizer` over existing per-person `pose_33` observations. Canonical anatomical left/right wrist and shoulder landmarks are compared in normalized-image y coordinates; each side remains separately available.
- Defaults are minimum supplied confidence **0.5**, visibility **0.5**, and vertical separation **0.05** normalized image height. Missing landmarks/quality, low scores, invalid coordinates, and unsupported topology/coordinate space remain UNKNOWN. Bent elbows are not restricted; no hand detector or temporal signal is used.
- Added typed results with entity/tracking/stream identity, evaluated landmark evidence, four-way overall classification, and candidate-specific MATCH/NO_MATCH/UNKNOWN. Added opt-in `body.raised_hands` capability and strict `RAISED_HAND_IS` rules for LEFT/RIGHT/BOTH/NONE.
- Added an explicit local pose-video preview with optional JSONL, and marked pose body coordinates as `normalized_image` in Tasks and Holistic adapters. No model files were downloaded and no real-video inference was run for this phase.
- Verification: focused hand, perception, scene, rule, compiler, public API, and preview suites: **241 passed, 5 skipped**. Full pytest suite: **286 passed, 6 skipped**. Synthetic tests do not establish real-world accuracy. See `docs/raised-hand-recognition.md`.
- The example CLI was verified with `python examples/raised_hand_recognition.py --help`. A local pose model and sample videos are present, but no real-video inference was run in this phase.

## Phase 10.4 — temporal hand gestures

- Added opt-in `TemporalHandGestureRecognizer` over the existing three static hand gesture results. State is isolated by `(stream_id, tracking_id)` and requires real identities; per-frame entity IDs remain evidence only.
- Added typed immutable snapshots and `GESTURE_STARTED`, `GESTURE_HELD`, `GESTURE_CHANGED`, `GESTURE_ENDED`, and `GESTURE_INTERRUPTED` events. Events flow through the existing `Vision.on(...)` callback system; snapshots and events can be written to JSONL. Identity collisions are stateless and do not merge hand results.
- Added provisional configurable defaults: 3 consecutive observations, 1.0-second hold, and 0.5-second maximum gap. UNKNOWN, missing hands, timestamp discontinuity, explicit reset, and stream end interrupt continuity.
- Added `hands.temporal_gestures`, strict temporal gesture rule operators; existing `HOLD_FOR` expresses a stable gesture duration.
- Added `examples/temporal_hand_gestures.py` and deterministic synthetic tests. No real-video temporal evaluation was run; these defaults and synthetic results do not establish real-world accuracy. See `docs/temporal-hand-gestures.md`.
- Verification: focused temporal, existing hand, perception, scene, rule/compiler, public API, and preview suites: **218 passed, 4 skipped**. Full pytest suite: **310 passed, 6 skipped**.
- Example CLI verified with `python examples/temporal_hand_gestures.py --help`; no model inference was run for Phase 10.4.

## Not verified / not implemented

### Phase 10.1 — deterministic individual finger states

- Added opt-in provider-independent recognition for thumb, index, middle, ring and pinky `EXTENDED` / `FOLDED` / `UNKNOWN` states on the documented `hand_21` topology.
- Uses joint angles and normalized palm-relative geometry with configurable, validated thresholds; scene metadata includes angles, confidence availability, handedness, tracking ID, topology, and missing/invalid geometry diagnostics.
- Added the strict `FINGER_STATE_IS` operator and real-video preview example. No gesture combinations are implemented.
- Synthetic geometry and rule tests pass. No labelled real-video evaluation or real-camera/model validation has been performed; general accuracy is not established.

- Real MediaPipe inference has not run in this environment. Model compatibility and native installation must be verified with the optional integration suite.
- The Ultralytics/PyTorch/torchvision version combination is pinned based on official package and compatibility metadata, but was not installed or run because the configured package proxy refused connections.
- No trained model weights are bundled.
- No camera hardware was opened; camera behavior is covered with a mocked capture source.
- Cross-adapter identity fusion is intentionally not performed; tracking IDs are scoped per detector source.
- Phase 4.1 semantic interpretation measured 0.96 against the original checked-in 100-item labels; the four expected-feature label conflicts remain visible in the diagnostic report. The additional 23 paraphrase tests are deterministic mock-provider regressions and do not increase the measured local-model accuracy figure. This narrow dataset score is not a general natural-language accuracy guarantee.
- No real webcam run or end-to-end inference with installed MediaPipe model assets has been performed.
- Temporal hand gesture recognition covers supported hand signs only; it does not add temporal arm-raising, eye-state, or person-object interaction semantics.
- The debug overlay benchmark and camera visualization have not been run in this workspace; throughput depends on CPU, image size, and OpenCV build.
- Long-term object tracking and semantic fusion across perception modules remain unimplemented.

# Phase 10.5 — Temporal pose actions

- Added provider-independent `TemporalPoseActionRecognizer` consuming existing `RaisedHandRecognitionResult` observations. Per-side state machines establish a debounced baseline and emit `RAISING_HAND`, `LOWERING_HAND`, and `ACTION_INTERRUPTED` events through existing `Vision.on(...)` callbacks.
- Opt-in config: `temporal_pose_actions`; capability: `body.temporal_pose_actions`; strict rule operator: `POSE_ACTION` with action value and optional `LEFT`/`RIGHT` attribute. Defaults are 3 agreeing observations and a 0.5-second maximum source-timestamp gap; these are provisional operating settings.
- Added local-video example and synthetic deterministic tests. `python examples/temporal_pose_actions.py --help` verified. Focused tests: 84 passed. Full suite: 315 passed, 6 skipped.
- No real-video action accuracy validation was run. Prior available clips were unsuitable for wrist-to-shoulder geometry validation; no accuracy claim is made.

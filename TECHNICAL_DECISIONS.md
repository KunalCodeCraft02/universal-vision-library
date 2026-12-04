# Universal Vision Library — Technical Decisions

This is an initial decision record. Items marked **Proposed** are architecture choices for implementation, not completed code. Revisit them with evidence from compatibility spikes and benchmarks.

## D-001: Python baseline

**Proposed:** Python 3.11 is the declared baseline. Avoid syntax/runtime features newer than 3.11 in the public package. Validate native dependencies on each claimed platform before publishing support.

## D-002: Layered and optional architecture

**Proposed:** Core contracts, rule evaluation, and temporal logic must not import parser, llama.cpp, OpenCV, or MediaPipe modules. Adapters are optional extras and lazy imports. The rule engine is backend-independent by construction.

**Reason:** Enables unit testing without native dependencies and makes deterministic behavior available to users who do not want local LLM parsing.

## D-003: Local-only natural-language parsing

**Proposed:** use SmolLM2-135M-Instruct in GGUF through llama.cpp as the initial local parser. No cloud AI APIs, API keys, or network inference. Model acquisition is a separate explicit setup operation; parsing itself accepts a local model path/runtime.

**Risk:** Small model capacity may be inadequate for varied language or long temporal rules. Quality is a release gate, not an assumed property. If it cannot satisfy parse quality, improve constrained output, examples, supported language scope, or offer deterministic programmatic rule construction; do not conceal failure.

## D-004: Structured rules, never generated code

**Proposed:** parser output is versioned JSON parsed into strict Pydantic discriminated unions, then semantically validated and compiled to a closed rule AST. Do not use `eval()` or `exec()`. Do not execute generated Python or accept arbitrary expressions.

**Reason:** Explicit validation, stable serialization, explainable failures, and a reviewable security boundary.

## D-005: Strict unsupported-instruction behavior

**Proposed:** unknown operators, unavailable detector capabilities, ambiguous units, and unrepresentable language return typed errors with paths/reasons. No silent truncation or dropping of parts of the instruction. Parser retry, if used, is bounded and reported.

## D-006: Scene normalization with provenance

**Proposed:** adapters emit deltas normalized into a versioned scene snapshot. Every geometry or attribute carries source/provenance and explicit units/coordinate-space semantics. Confidence is source-specific and not presumed calibrated. Missing, stale, unknown, and negative are distinct states.

**Reason:** Enables multi-backend rules while retaining enough information to debug disagreements and coordinate ambiguity.

## D-007: Identity and fusion are explicit

**Proposed:** per-adapter track IDs are scoped and cannot be equated across modules. Cross-module association is an explicit component that reports uncertainty and provenance; it is not hidden in the rule engine.

## D-008: Temporal evaluation is deterministic state

**Proposed:** temporal operators consume ordered monotonic timestamps and explicit state per stream/rule. Define gap, reset, out-of-order, hold-duration, and event repeat/cooldown behavior before release. Inject clock/timestamps for tests; bound history.

## D-009: Callbacks are registered developer code

**Proposed:** only callbacks supplied/registered by the developer may execute. Rules can request named event/action types, never provide callback source or import path. Document callback thread, ordering, exception, and backpressure behavior before enabling asynchronous dispatch.

## D-010: CPU is baseline; acceleration is optional

**Proposed:** every supported workflow has a CPU path. GPU-specific packages and flags are opt-in and isolated. Do not claim acceleration or frame-rate targets until measured for a pinned configuration.

## D-011: Explicit model provenance and license review

**Proposed:** model binaries are not bundled by default. A manifest records exact repository, revision, URL, checksum, size, license, attribution, and compatibility. Library code license does not imply weight license. Review each MediaPipe task model independently and each future detector independently.

**Known references at drafting:** SmolLM2-135M-Instruct declares Apache-2.0; llama.cpp is MIT; MediaPipe source is Apache-2.0; OpenCV 4.5+ is Apache-2.0. Pydantic, NumPy, and pytest licenses are to be verified against the pinned distributions at Phase 0. Ultralytics artifacts may be AGPL-3.0 or enterprise-licensed; do not select them without an explicit project licensing decision.

## D-012: Dependency policy

**Proposed:** keep rule-only installation as small as possible. Declare parser/perception libraries as extras if technically viable. Pin tested ranges in project metadata and lock development environments. Do not claim package compatibility based solely on upstream version labels.

## D-013: Diagnostics without image leakage

**Proposed:** structured diagnostics include adapter failures, stale data, parser attempts, rule decisions, and timing. Raw images are excluded from logs by default. Debug overlays/traces are opt-in and local unless the user explicitly exports them.

## Decision review triggers

Revisit D-003 after parser quality measurements; D-006/D-007 after the first multi-task integration; D-009 before concurrent event processing; D-010 after platform benchmarks; and D-011 before distributing any model artifact or adding an object detector.

## D-014: Ultralytics integration deferred (superseded)

**Status: Superseded by D-015.** This earlier decision deferred Ultralytics
pending an explicit distribution choice. The project owner has since selected
AGPL-3.0 distribution and explicitly authorized an optional community-license
integration.

## D-015: Project license and optional Ultralytics provider

**Status: Approved by project owner.** UVL-authored code is licensed under the
GNU Affero General Public License v3.0 (AGPL-3.0). UVL may provide an optional
Ultralytics YOLO provider under the community AGPL terms. Do not bundle
pretrained weights; users must configure a local checkpoint path. Keep
MediaPipe ObjectDetector as the default object provider.

Ultralytics states that its community AGPL code and models require the
applicable entire project to be released under AGPL-3.0. Proprietary/private
production use and commercial deployment must be reassessed against the
Ultralytics Enterprise licensing terms before use. See
`THIRD_PARTY_NOTICES.md` and `docs/ultralytics-provider.md` for the recorded
model provenance, unresolved checkpoint checksum, dependency/runtime caveats,
and installation guidance.

## D-016: Explicit deterministic hand finger-state recognition

**Status: Implemented in Phase 10.1.** Finger-state recognition is opt-in and
provider-independent over UVL's standardized `hand_21` observation topology.
The recognizer does not import native detector frameworks and returns
`UNKNOWN` for unsupported topology, invalid/missing points, low confidence, or
ambiguous geometry. `hands.finger_states` is advertised only when recognition
is enabled and a registered hand-landmark backend exists. Rules support only
one named finger's `EXTENDED` or `FOLDED` state. This decision does not add
combined gestures or claim evaluated real-world recognition accuracy; see
`docs/hand-finger-recognition.md`.

## D-018: Provider-independent raised-hand recognition

**Status: Implemented in Phase 10.3.** Raised-hand status is derived only from
the person's canonical `pose_33` wrist and corresponding shoulder landmarks in
normalized image coordinates. LEFT/RIGHT are anatomical pose-topology sides.
The initial configurable thresholds are 0.5 minimum supplied confidence,
0.5 minimum supplied visibility, and 0.05 normalized vertical separation.
Per-side UNKNOWN is preserved, and the result records candidate tri-states so
rules can distinguish a decisive non-match from insufficient evidence. The
opt-in capability is `body.raised_hands`; the closed rule operator is
`RAISED_HAND_IS`. No temporal inference or real-world accuracy claim is made.
See `docs/raised-hand-recognition.md`.

## D-019: Temporal hand gestures reuse static recognition and UVL identity

**Status: Implemented in Phase 10.4.** Temporal gesture state consumes the
existing three `HandGestureRecognitionResult` candidates and is opt-in. State
is keyed by `(stream_id, tracking_id)`; absent IDs cannot produce continuity.
The provisional defaults are three consecutive observations, a one-second
hold, and a 0.5-second maximum observation gap. UNKNOWN, missing detections,
timestamp discontinuities, reset, and stream termination interrupt state
rather than ending it as a known neutral gesture. Events use UVL's existing
`VisionEvent` callback path, and rules consume typed temporal operators through
the existing evaluator. No new detector, tracker, or learned model is added.
Defaults have not been validated against labelled real video; see
`docs/temporal-hand-gestures.md`.

## D-017: Dimension-aware 2D hand geometry

**Status: Implemented in Phase 10.1.4.** `hand_21` landmarks tagged
`normalized_image` require original source width and height before any
Euclidean 2D angle or distance calculation. The recognizer converts x/y to
source-pixel coordinates exactly once, uses a wrist-local origin and
palm-relative scale, and leaves public normalized coordinates and z untouched.
Missing or invalid dimensions return UNKNOWN instead of falling back to
anisotropic normalized geometry. This remains provider-independent and does
not change thresholds, add temporal smoothing, or add combined gestures.
Measured evidence and limits are recorded in
`docs/hand-finger-recognition.md`.
## D-019: Temporal raised-hand transitions

**Status: Implemented in Phase 10.5.** Temporal pose actions consume immutable `RaisedHandRecognitionResult` values and are independently opt-in as `body.temporal_pose_actions`. Left and right baselines are isolated by `(stream_id, tracking_id)`, require three consecutive agreeing observations by default, and use source timestamps with a provisional 0.5-second maximum gap. A first stable MATCH establishes a raised baseline without a raising event. UNKNOWN and lifecycle/timestamp discontinuities discard continuity. LOWERING_HAND means transition from raised MATCH to non-raised NO_MATCH; it does not claim a resting arm or reconstruct the complete physical arm trajectory. These operating thresholds and synthetic tests do not establish real-video accuracy.

## D-020: Temporal hand motion recognition

**Status: Implemented in Phase 10.6.** The opt-in provider-independent engine recognizes WAVING from source-timestamped standardized hand_21 image landmarks, using the palm anchor and MCP span scale with lateral direction-change hysteresis. The initial supported action is only WAVING; handedness is provider metadata. Provisional defaults and known limitations are documented in docs/temporal-hand-motion.md; no labeled-video accuracy claim is made.

**Phase 10.6.2 lifecycle clarification:** `WAVING_INTERRUPTED` is emitted only when a motion candidate or confirmed wave loses continuity. Ending an IDLE track is not a motion interruption. This avoids lifecycle events that imply motion where no candidate existed; candidate interruption payloads retain the candidate start timestamp. Labeled real-video accuracy remains unestablished.

**Phase 10.6.3 lifecycle clarification:** A reliable same-track observation after the source-time inactivity timeout ends a confirmed wave exactly once; the end event retains the candidate-based wave start and computes duration from source timestamps. Normal end now clears the candidate timestamp so later cleanup cannot emit an interruption for the completed activation. A pending candidate reports `COLLECTING_MOTION`, even before its first reversal. `PerceptionManager.reset_stream()` returns temporal interruption events for the public API callback dispatcher. Tracking IDs remain independent; real-video inactivity ending and cross-ID physical identity are still unverified.

## D-021: V1 packaging and developer verification

**Status: Implemented in Phase 11.0.** Keep the core dependency set small and
provider integrations optional. The development extra contains the test and
build requirements, including NumPy; package metadata uses the SPDX
`AGPL-3.0-only` expression and distributes both `LICENSE` and
`THIRD_PARTY_NOTICES.md`. `MANIFEST.in` includes developer documentation and
examples in the sdist while excluding tests, local data, downloaded models,
virtual environments, and validation artifacts. CI tests Python 3.11-3.14 on
Windows and Ubuntu and builds wheel/sdist without downloading local model
weights. This automation is a configured gate, not evidence that the hosted
matrix has already passed; do not claim release readiness until it has run.

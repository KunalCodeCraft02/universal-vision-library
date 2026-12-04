# Universal Vision Library - Architecture

## Phase 10.6 temporal hand motion

The opt-in `TemporalHandMotionRecognizer` consumes UVL `Entity`/`Observation` pairs after provider inference and tracking. It reads canonical `hand_21` landmarks and validated image dimensions, independently keyed by stream and native tracking ID. It shares the event dispatcher, scene attributes, capability registry, and rule evaluator; it does not create another detector, tracker, or perception model. See [temporal hand motion](docs/temporal-hand-motion.md).

**Status:** Phases 1-7 contracts, deterministic rule engine, perception layer, local instruction compiler, central pipeline, public developer API, and optional debug visualization are implemented. Phase 9 adds an optional, explicitly selected Ultralytics object detector. Native Ultralytics runtime/model inference is not yet validated in this workspace because package installation is blocked by the configured proxy.

## 1. Goals and boundaries

Universal Vision Library (UVL) is a Python 3.11 framework that converts developer-authored natural-language requests into validated, declarative rules evaluated against a standardized scene produced by pluggable local perception adapters. The LLM proposes structured intent only. It is never trusted to execute code, define executable expressions, or bypass validation. Deterministic rule evaluation must work without the parser, a model runtime, or any particular detector.

Initial supported deployment target is local CPU. GPU execution is an optional adapter/runtime capability and must not be required to install or use the core. Inputs are frames or timestamped frame streams supplied by the caller; camera ownership and capture are optional utilities, not a prerequisite for the API.

Out of scope for the initial architecture: cloud inference, training models, arbitrary generated Python, implicit downloading of model weights, and promises of universal detection accuracy.

## 2. Proposed package structure

```text
src/universal_vision/
  __init__.py
  api.py                 # User-facing VisionSession / compile_instruction facade
  errors.py              # Stable typed public exception hierarchy
  config.py              # Explicit config and resource policies
  instruction/
    models.py            # Pydantic AST/schema for supported rules
    parser.py             # Parser protocol and local LLM implementation
    prompt.py             # Versioned prompt and output-format instructions
    semantic.py           # Capability, reference, and unit validation
  scene/
    models.py            # Versioned scene/entity/landmark contracts
    geometry.py          # Coordinate-space and geometry helpers
  perception/
    protocols.py         # Adapter, capability, and frame protocols
    pipeline.py          # Dispatch, scheduling, normalization
    adapters/
      mediapipe_tasks.py # Optional MediaPipe Tasks adapters
      objects.py         # Future object detector adapters
  rules/
    ast.py               # Closed rule node types
    compiler.py          # Validated instruction to rule plan
    evaluator.py         # Pure deterministic snapshot evaluation
    temporal.py          # Stateful event windows and sequence evaluation
  events/
    models.py            # Event payload and delivery outcomes
    dispatcher.py        # Ordered callback dispatch and error policy
  runtime/
    protocol.py          # Local language-model runtime interface
    llama_cpp.py         # Optional llama.cpp integration
  visualization/
    draw.py              # Scene/rule overlays
    debug.py             # Diagnostics and trace serialization
  resources/
    manifest.py          # Model metadata, hashes, provenance, license refs
tests/
  unit/                  # Core contracts and deterministic engine
  adapters/              # Optional backend integration tests
  fixtures/
```

The `scene`, `rules`, and event value types form the backend-independent core. Optional adapters are imported lazily. Importing the core must not initialize a native runtime, download a model, or open a camera. MediaPipe and OpenCV are optional dependencies and are not imported by the rule engine.

### Perception layer (implemented)

`perception.base.PerceptionBackend` defines `initialize`, `detect`, `process_frame`, `get_capabilities`, and `close`. `PerceptionManager` only initializes and executes explicitly enabled registry entries. Multiple enabled adapters receive the same `Frame`; their real output detections are merged into one `SceneState`. A detector returning no detections produces an empty batch, never a synthetic entity. Runtime/model failures raise `PerceptionError`.

The built-in default adapters are lazy MediaPipe Tasks Hand, Face, Pose, and Object detectors. Each uses CPU delegation and a caller-supplied model path. The optional `yolo` extra registers the explicitly selected `UltralyticsYOLOBackend`; it requires a user-supplied local object-detection checkpoint and does not download weights. `MediaPipeObjectDetector` remains the default. The Ultralytics backend emits normalized boxes, class IDs/labels, confidence, model/provider/source/device metadata, and frame/stream metadata. Its model confidence remains provider-specific. Tracking is opt-in, uses one model/tracker instance per `Frame.stream_id`, retains native tracker IDs in a provider/stream/generation namespace, and leaves an ID absent when the native tracker returns none. `PerceptionManager` preserves native tracking IDs and continues using its existing IoU association only for detections whose tracking policy requests UVL association. Stream identity is caller-addressable via `Frame.stream_id` and `Vision.reset_stream()`; built-in frame sources generate unique stream IDs. No identities are associated across providers.

Per-model download, license, and optional integration test instructions are in `models/README.md`.

## 3. Layer boundaries and interfaces

### Public API (proposed)

```python
session = VisionSession(
    instruction="Alert when a person raises both hands for 2 seconds",
    parser=LocalInstructionParser(...),
    adapters=[hand_adapter, pose_adapter],
    callbacks=[on_event],
)
session.process(frame, timestamp=timestamp_seconds)
```

This is illustrative, not an implemented API. The final API should expose explicit lifecycle methods (`start`, `process`, `close` or context manager), deterministic configuration, and typed results. Compilation should also be available without a camera/session so parsing and validation can be tested separately.

### Key protocols

```python
class InstructionParser(Protocol):
    def parse(self, text: str, capabilities: CapabilitySet) -> ParseResult: ...

class PerceptionAdapter(Protocol):
    @property
    def capabilities(self) -> CapabilitySet: ...
    def process(self, frame: FrameInput) -> SceneDelta: ...
    def close(self) -> None: ...

class RuleEvaluator(Protocol):
    def evaluate(self, plan: RulePlan, scene: SceneSnapshot,
                 state: TemporalState) -> EvaluationResult: ...

class EventDispatcher(Protocol):
    def dispatch(self, events: Sequence[VisionEvent]) -> DispatchResult: ...
```

Interfaces should use immutable or defensively copied values at layer boundaries. Runtime-specific objects (MediaPipe results, llama.cpp contexts, OpenCV matrices) must not escape their adapter modules.

## 4. Instruction and rule data contract

The parser (when implemented) returns a versioned JSON document, then Pydantic validates its structure, and a separate semantic validator checks meaning against known capabilities and a closed vocabulary. `RuleDefinition` and recursive `ConditionDefinition` are the Phase 2 JSON-compatible rule contract. The compiler converts these models into frozen typed AST dataclasses with deterministic node paths. Never accept free-form source code, Python expressions, arbitrary class names, or arbitrary module paths.

Proposed top-level shape:

```json
{
  "schema_version": "1.0",
  "intent": {
    "conditions": [
      {"type": "count", "entity": "hand", "where": {"type": "raised"}, "operator": ">=", "value": 2}
    ],
    "temporal": {"type": "for_duration", "duration_seconds": 2.0},
    "action": {"type": "emit_event", "name": "both_hands_raised"}
  }
}
```

The discriminator is illustrative; the final JSON spelling remains open until the schema is implemented. The invariant is a closed, discriminated union with explicit entity predicates, comparisons, time durations, spatial relations, and actions.

Supported node families include:

- entity selection by canonical kind and optional labels;
- landmark/attribute predicates with explicit units and confidence thresholds;
- numeric comparison/count and boolean composition (`all`, `any`, `not`);
- spatial relation (`inside`, `overlaps`, `left_of`, `near`, `distance` with coordinate frame);
- temporal forms (`for`, `within`, `rising_edge`, ordered `sequence`);
- actions limited to event emission and registered callback identifiers.

The deterministic rule implementation supports `ALL`, `ANY`, `NOT`; `EQUALS`, `GREATER_THAN`, `LESS_THAN`, `DISTANCE_BELOW`, `DISTANCE_ABOVE`, `ANGLE_BETWEEN`, `POSITION_INSIDE`, `POSITION_OUTSIDE`, `GESTURE_IS`, `POSE_IS`, `MOVEMENT_IS`, `ENTITY_PRESENT`, `TRACKED_ENTITY_PRESENT`; and count/relationship predicates. `TRACKED_ENTITY_PRESENT` only matches entities carrying a persistent `tracking_id`; it requires the matching entity tracking capability. `ConditionRegistry` maps each operator to a handler. Distances use normalized image-plane bounding-box centers, not metric 3D units. Landmark and attribute field meaning remains adapter-defined and is matched literally. Counts include only entities with observations meeting the configured confidence threshold.

Unknown node kinds, invalid references, missing detector capabilities, ambiguous units, contradictory bounds, invalid time windows, and unsupported temporal semantics are explicit compilation failures. There is no “best effort” silent dropping. Errors should identify a JSON path and explain whether the parser should retry or the developer must change the request.

## 5. Universal scene representation

Scene data is a timestamped, source-aware snapshot with a stable schema version. All values are expressed in documented coordinate frames and units. A detector result is a `SceneDelta`; the merger creates a normalized snapshot and maintains track identity only where an adapter or tracker can support it.

### Proposed core records

- `SceneSnapshot`: `schema_version`, `frame_id`, `timestamp_seconds` (monotonic stream clock), `image_size`, `coordinate_space`, `entities`, `relationships`, `diagnostics`.
- `Entity`: stable-for-track `entity_id`, `kind` (person/hand/face/object/unknown), optional `label`, `confidence` in `[0,1]`, `track_id`, `source`, `observed_at`, `valid_for_seconds`, `attributes`, optional `geometry`.
- `Geometry`: zero or more 2D/3D points, axis-aligned or rotated box, polygon, or mask reference; explicit units and coordinate-space id.
- `LandmarkSet`: named indexed points with normalized or pixel coordinates, optional z/depth semantics, per-point confidence, topology identifier, and provenance.
- `Relationship`: typed directed or symmetric relation, subject/object entity ids, confidence, source, and any measured value with units.
- `AttributeValue`: typed JSON scalar/list/record with a namespaced key, confidence, validity interval, provenance, and unit where numeric.
- `Diagnostics`: missing/failed adapter, dropped-frame, and stale-data indicators; never encode absence as a negative detection.

Coordinate policy: each point references a coordinate space (for example `image_normalized_2d`, `image_pixel_2d`, or adapter-declared `world_meters_3d`). Conversions must be explicit; normalized coordinates use `[0,1]` against a stated image orientation. `z` from a model must not be called metric depth unless that model documents it as such. Timestamp clock domain and image orientation are required. Missing, stale, and unknown are distinct from false/zero.

Identity policy: entity ids are snapshot ids; track ids are optional and scoped to one stream/session. IDs from separate adapters are not assumed to refer to the same physical subject. Cross-module entity association is a separate, uncertainty-bearing component and must not be invented by the rule engine.

## 6. Rule execution lifecycle

1. **Configure:** load only explicitly requested local runtime/model resources; verify file existence, hashes when pinned, provenance, compatibility, and license metadata.
2. **Parse:** local model receives natural language plus supported capability catalogue and produces bounded JSON. Apply output/token/time limits. No network access is part of inference.
3. **Validate:** parse JSON with strict Pydantic models (extra fields forbidden), then semantic validation against installed adapter capabilities, names, units, and rule budgets.
4. **Compile:** build immutable rule AST / execution plan. No Python generation or dynamic expression compilation.
5. **Process frame:** adapters process a frame independently; normalize outputs into deltas; merge into a scene snapshot. Preserve source failures as diagnostics.
6. **Evaluate:** deterministic evaluator reads snapshot plus temporal state, updates bounded temporal windows, and produces typed rule outcomes. Snapshot rules are pure; temporal rules are deterministic given ordered timestamps and prior state.
7. **Emit:** create events on explicit transitions/policies (edge-triggered default for conditions; configurable repeat/cooldown). Include rule id, event time, evidence entity ids, confidence summary, and trace reference.
8. **Dispatch:** invoke only developer-registered callbacks, in documented order and error isolation policy. Callback failures are reported; they do not mutate evaluation state retroactively.
9. **Observe/close:** optional visualization/traces expose normalized scene and evaluation reasons; close adapters/runtime and release resources idempotently.

The evaluator's temporal state is per rule, AST node, tracked subject, and stream. `RuleEvaluator.evaluate(rule, scene)` retains the backward-compatible `default` stream; callers processing multiple streams pass a stable non-empty `stream_id`. `reset(rule_id=None, scope_id=None, stream_id=None)` can clear one rule/scope in one stream or clear all streams. `max_gap_seconds` is an optional positive finite constructor setting; when adjacent evaluations for a rule/scope exceed it, temporal and edge state resets before the new snapshot is evaluated. With no gap limit, only strict timestamp monotonicity applies. The evaluator supports hold duration, within-window, ordered sequence with timeout, cooldown pulses, rising edges, and falling edges. A false/missing child resets hold duration. Event results are rising-edge triggered by default. A sequence cannot be satisfied across unrelated streams. State is in memory; history/window size is bounded by the operators' scalar state rather than storing frame history.

The Phase 2 rule contract is strict and closed. Predicates, counts, geometry, and relationship operators are evaluated only against standardized `SceneState` entities and observations. Logical composition supports nested `ALL`, `ANY`, and `NOT`; temporal composition supports `HOLD_FOR`, `WITHIN`, `SEQUENCE`, `COOLDOWN`, `RISING_EDGE`, and `FALLING_EDGE`. Unsupported operators or malformed operator fields fail schema validation/compilation instead of being ignored. Unit tests use constructed scene snapshots and do not invoke perception adapters.

## 7. Error and security model

Use typed errors: `ParseError`, `SchemaValidationError`, `SemanticValidationError`, `UnsupportedCapabilityError`, `ModelResourceError`, `AdapterError`, `EvaluationError`, `CallbackError`. Public results should distinguish no detection, unavailable capability, adapter failure, stale data, and rule false. Redact frame contents from logs by default. Bound prompt size, response size, rule complexity, number of entities, and temporal buffers. Callbacks are user code and run with the caller's privileges; UVL does not sandbox them. The parser and serialized rule format cannot request callback source code.

## 8. Local natural-language compiler (implemented)

`ai.provider.LocalLLMProvider` sends unauthenticated HTTP requests only to loopback llama.cpp (`http://127.0.0.1:8080/v1` by default); proxy environment variables are bypassed. It checks the configured GGUF file and loaded local model endpoint, requests JSON Schema constrained output, and has no hosted provider or fallback. The endpoint is configurable but remote hosts and credentials are rejected.

`InstructionParser` wraps provider output through strict JSON decoding, the closed Pydantic `InstructionResponse`, semantic inspection against the explicitly registered capability set, and `rules.compiler.compile_rule`. Unsupported requests and clarification requests are explicit results. Intent checks preserve named sequence order, persistent tracking, explicit object-class predicates, and all named entities; uncertain or unsupported semantics are rejected or clarified instead of being simplified. A lexical guard catches known unsupported feature families before inference. Capability metadata from adapters names only features they actually emit; a model response cannot manufacture support. `MockLLMProvider` is a test seam and is never selected automatically.

The benchmark at `data/instruction_eval.jsonl` contains 100 labeled phrases. `scripts/evaluate_instruction_compiler.py` reports valid JSON rate, semantic interpretation accuracy, unsupported precision/recall, module selection, and rule compilation success with denominators. No accuracy is claimed until measurements run against the local model. Setup and exact-artifact licensing guidance are in `docs/local-instruction-compiler.md`.

## 9. Complete pipeline (implemented)

`core.engine.VisionEngine` composes the local parser, feature registry, `PerceptionManager`, deterministic `RuleEvaluator`, frame source, and event dispatcher. Instructions compile before processing. The manager chooses a deterministic minimal set of registered backends covering all rule features and enables only those backends; capabilities are read without loading their models. Existing selected backends remain initialized when more rules are added.

Each frame is checked for strictly increasing timestamps, processed once by each selected detector, normalized by `PerceptionManager` into a `SceneState`, and evaluated against each rule. The evaluator retains independent state keyed by rule, AST path, and subject scope. Only triggered transitions become `VisionEvent` records. User callbacks execute on a separate worker consuming a bounded queue; callback errors and queue overflow are logged and exposed. Camera-loop failures are reported to the optional error handler and retried up to a configured consecutive-failure limit. `close()` releases the frame source and enabled adapters and stops the event worker. `processing_hz` discards over-rate frames before inference to limit work and avoid stale camera backlog.

The example at `examples/webcam_pipeline.py` uses the real local llama.cpp provider, MediaPipe adapters, and OpenCV camera source. Its execution requires the GGUF, task model files, dependencies, and an accessible camera; it has not been represented as a successful hardware integration here. The end-to-end unit tests use mock providers, detections, and frames.

## 10. Public API (implemented)

`universal_vision.create` returns a `Vision` session configured with exactly one natural-language instruction or explicit `RuleDefinition`. `Camera`, `Video`, and `Image` are source constructors. The session provides blocking `start`, thread-safe stop requests, event-name filtered `on`/`off`, rule explanation, preview overlays, and JSON configuration save/load. `VisionConfig` keeps source, model paths/endpoint, selected module registry, processing cadence, debug mode, and MediaPipe CPU/GPU delegate settings in one strict serializable contract. Runtime callbacks and custom managers are excluded from saved JSON.

### Provider registration (Phase 5)

`PerceptionManager.register_factory(name, factory, provider=..., capabilities=...)` registers a lazy backend. Declare a `DetectorCapabilities` value up front; the manager uses it during strict compiler validation and minimal set selection without constructing the backend. The factory runs only when the selected backend is enabled, and the returned backend must match the registered name and declared capabilities. `provider` is a stable provider identifier; optional `metadata` can carry model name, source identifier, version, device and limits. Providers with configuration can pass a closed Pydantic class through `config_model=` and a dictionary or model instance through `configuration=`; it is validated before registration and passed to the factory on selection. No import path or executable configuration is accepted. Custom managers can be injected through the typed `uv.create(..., manager=manager)` argument. The built-in API registers MediaPipe Tasks factories lazily, preserving the legacy `modules`, model-path and delegate settings. `VisionConfig.provider_backends` accepts closed MediaPipe backend configuration records and rejects unknown fields.

Phase 6 adds `MediaPipeHolisticBackend` as an optional single-subject combined provider. It emits separate body, face, left-hand and right-hand detections from explicit result fields, optionally carries raw face blendshape scores, and does not classify emotion, eye state or gestures. The manager can select it to cover body, face and hands together; existing single-family MediaPipe factories remain selectable. Holistic's normalized image landmarks use normalized x/y. World landmarks in meters are omitted because the current scene `Landmark` contract has no unit-aware world-coordinate type. The installed environment used for implementation reported MediaPipe 1.2.3 and exposed `HolisticLandmarker`, `HolisticLandmarkerOptions` and `RunningMode.VIDEO`; no installed dependency was upgraded. The optional `holistic` extra requests MediaPipe >=0.10.33, where the Python API was re-exposed, and runtime checks report any missing API explicitly.

Phase 7 preview draws boxes, labels, track IDs, confidence, FPS/frame count, and topology-tagged landmarks on a copy of the original frame after scene/rule evaluation. The completed canvas is fit into a 1280x720 letterboxed display by default; detector coordinates and rule results stay in source-frame coordinates. `PreviewOptions` controls each overlay and maximum display size. The documented topology registry in `universal_vision.debug.LANDMARK_TOPOLOGIES` registers `hand_21`, `pose_33`, and `face_478`; hand/body connections follow named UVL adapter mappings. Dense face points and MediaPipe's published `FACE_LANDMARKS_TESSELATION` connections are disabled unless `show_face_mesh=True`. If that optional MediaPipe connection registry is unavailable, face points can still display without connections. Unknown topology IDs also draw no connections; `wholebody_133` is not registered because no current adapter produces it.

The API translates implementation errors into stable public exceptions. It reports missing models, offline local LLM, invalid instructions/configuration, unsupported capabilities, unavailable detectors/cameras, callback errors, and preview errors without exposing raw stack internals. GPU delegate selection is opt-in and depends on the installed runtime/hardware. Current detector limitations remain explicit; the requested raised-arm-and-hold example cannot compile until arm-position perception is provided.

## 10.1 Deterministic hand finger states

The opt-in `HandFeatureRecognizer` consumes standard UVL `Entity`/`Observation` values and supports only the inspected `hand_21` topology with normalized-image coordinates. The MediaPipe hand and Holistic adapters tag these coordinates and emit the same ordered names. Recognition runs in `PerceptionManager` only when explicitly enabled, enriches standardized hand observation attributes, and exposes `hands.finger_states` only when an active recognizer and registered hand-landmark backend are available. The strict `FINGER_STATE_IS` rule evaluates an individual finger's `EXTENDED` or `FOLDED` value; unknown/missing values do not match. No native vision framework is imported by the recognizer. Detailed geometry thresholds, handedness caveats, topology mapping and limitations are documented in `docs/hand-finger-recognition.md`.

## 10.2 Deterministic static hand gestures

The opt-in `HandGestureRecognizer` reuses each hand's `HandFeatureRecognitionResult`; it introduces no detector or alternate finger classifier. It emits independent typed results for `PEACE_SIGN`, `POINTING`, and `OPEN_PALM`, with required states, explicitly ignored fingers, matched/unmet conditions, and `MATCH`/`NO_MATCH`/`UNKNOWN`. UNKNOWN and missing required states cannot satisfy a gesture. The existing closed `GESTURE_IS` rule is reused; for hand entities only the three defined labels are accepted, and evaluation requires that candidate's status to equal MATCH. The `hands.static_gestures` capability is available only when enabled with a compatible hand-landmark backend, and the natural-language compiler validates the same typed predicate. Preview and optional JSONL output retain per-hand entity/tracking/stream identity. Closed fist and pinch are not advertised. See `docs/static-hand-gestures.md`.

## 10.3 Deterministic raised-hand recognition

The opt-in `RaisedHandRecognizer` consumes existing BODY/PERSON entities and their same-entity `pose_33` observations. Both MediaPipe Pose Tasks and Holistic adapters emit normalized image landmarks named `left_wrist`, `left_shoulder`, `right_wrist`, and `right_shoulder`; body observations explicitly tag `coordinate_space=normalized_image`. Per-side wrist-to-corresponding-shoulder y separation is compared with a configurable 0.05 normalized vertical margin; supplied confidence/visibility must each meet the configurable 0.5 minimum. Missing quality, landmarks, unsupported topology/coordinate metadata, and invalid values remain UNKNOWN. No elbow or hand detector is used. Results preserve entity, tracking, and stream IDs and retain both side results plus rule-candidate tri-states. `RAISED_HAND_IS` supports LEFT, RIGHT, BOTH, and NONE and is gated by `body.raised_hands`. The current-pose feature is opt-in and provider-independent; it adds no temporal recognition or model dependencies. See `docs/raised-hand-recognition.md` for aggregation rules and limits.

## 10.4 Temporal hand gesture recognition

`TemporalHandGestureRecognizer` consumes the existing three per-frame static
gesture results. It does not detect hands, recompute finger states, or infer
new labels. Its state is isolated by stream and existing tracking ID; missing
identity is stateless. Three consecutive observations, a one-second hold, and
a 0.5-second maximum observation gap are provisional configurable defaults.
Source timestamps drive hold duration. The state machine emits start, held,
changed, ended, and interrupted events and enriches existing hand observations
with temporal snapshots. Events flow through the existing `Vision.on(...)`
callback registry. `hands.temporal_gestures` gates strict temporal rule
operators and the existing `HOLD_FOR` rule node. UNKNOWN, missing observations,
identity loss, timestamp discontinuities, reset, and stream end interrupt
continuity; they do not become a neutral release. See
`docs/temporal-hand-gestures.md`.

## 11. Test seams

Each boundary can be exercised with fakes: parser JSON fixtures; schema/semantic validator tables; synthetic scenes for geometry and rule evaluation; fake adapters returning fixed deltas; fake runtime; fake clock; callback recorder/failure callback. Core unit tests must not download models, use a camera, or require network. Optional native integration tests are marked and report exact runtime/model versions. These are proposed seams, not existing tests.

## 12. Licensing and model provenance

Treat source code, Python wheels/native binaries, model weights, and training data as separate artifacts. Every shipped or downloaded artifact needs a manifest containing source URL, version/revision, checksum, copyright/license text, redistribution constraints, and attribution. Do not bundle model weights until reviewed. The mandatory SmolLM2 repository currently declares Apache-2.0, and llama.cpp declares MIT; retain notices. MediaPipe source is Apache-2.0, but each Tasks model asset must be checked at its exact download URL and revision; source licensing alone does not establish the model file's terms. OpenCV 4.5+ uses Apache-2.0; pin compatible releases and review optional components. Pydantic uses MIT, NumPy BSD-3-Clause, and pytest MIT; verify exact pinned distribution metadata at release time. Future object detector models require an explicit per-model choice and review; e.g. Ultralytics publishes AGPL-3.0 and a separate enterprise route, which may conflict with downstream distribution expectations. No detector backend or weights should be silently selected.

Licensing references checked while drafting:

- [SmolLM2-135M-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- [llama.cpp license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)
- [MediaPipe repository license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE)
- [OpenCV license](https://opencv.org/license/)
- [Ultralytics license options](https://www.ultralytics.com/license)

These references are not legal advice and do not replace review of the exact model assets and dependency versions selected for a release.


### Phase 10.1.3-10.1.4 hand geometry and diagnostics

Per-hand/per-frame geometry diagnostics are opt-in (`hand_feature_diagnostics`, default false; CLI `--diagnostics-jsonl`). They report supplied landmark x/y/z/confidence/visibility/presence without fabrication, measured angles and lengths, active thresholds, geometry quality, and determinable typed UNKNOWN reasons. `PerceptionManager` passes the original `Frame.width` and `.height` to the provider-independent recognizer. For supported normalized-image `hand_21` inputs, the recognizer converts x and y once into source-pixel coordinates, translates to the wrist, and computes 2D geometry there; z remains separate and unused. Public normalized landmarks and preview geometry are unchanged. Missing/invalid dimensions produce UNKNOWN. Diagnostics do not alter state decisions, and MediaPipe hand tasks provide no per-landmark visibility/presence/confidence. The classifier uses no native vision framework. See `docs/hand-finger-recognition.md` for measured synthetic and real-video results and the separate NORM_RECT investigation.
### Phase 10.5 temporal pose actions

`TemporalPoseActionRecognizer` consumes the existing immutable `RaisedHandRecognitionResult`; per-side `MATCH`, `NO_MATCH`, and `UNKNOWN` remain the geometry recognizer's authority. Its opt-in `body.temporal_pose_actions` capability maintains independent anatomical-side baselines per stream/tracking identity, debounces transitions using ordered source timestamps, and routes events through the existing callback dispatcher. Unknown input and lifecycle discontinuities interrupt continuity. See `docs/temporal-pose-actions.md` for semantics and limitations.

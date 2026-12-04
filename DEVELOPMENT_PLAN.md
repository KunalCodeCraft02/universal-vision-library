# Universal Vision Library — Development Plan

**Status:** Initial roadmap. Current implementation and verification are tracked in `PROJECT_STATUS.md`; the roadmap phase numbering predates the delivered package phases.

## Principles

- Build a useful deterministic core before depending on an LLM or native detector.
- Keep parser, runtime, perception, rules, and callbacks behind testable interfaces.
- Require explicit, explainable failure for unsupported intent.
- Keep model downloads opt-in and license/provenance tracked.
- Preserve CPU-only operation; treat acceleration as a capability.

## Phases and exit criteria

### Phase 0 — Repository foundation

Create project metadata and `src/` layout, supported Python declaration, license/README/contribution guidance, dependency groups, formatter/linter configuration, and CI matrix. Define public compatibility policy and model artifact policy.

**Exit:** clean install of core on supported Python 3.11 environments; CI executes unit suite; package imports without native model initialization or network access.

### Phase 1 — Contracts and deterministic core

Implement typed errors, versioned Pydantic instruction/scene/event contracts, coordinate/units conventions, capability models, synthetic scene fixtures, and deterministic geometry helpers. Keep the schema closed and strict.

**Exit:** schema rejects unknown fields/discriminators; coordinate and missing/stale-data semantics are documented and tested; contracts serialize round-trip.

### Phase 2 — Rule engine MVP

Implement rule AST/compiler for selection, attribute comparisons, counts, boolean composition, and simple spatial relations. Add temporal state for hold-duration, within-window, and ordered sequence with explicit stream/reset/gap handling. No language model required.

**Exit:** same input scenes/timestamps yield identical outcomes; all unsupported constructs fail explicitly; core evaluator has no imports from perception, MediaPipe, or llama.cpp.

### Phase 3 — Events and public API

Implement lifecycle/session API, event policies, registered callback dispatch, error isolation, fake-clock injection, and deterministic trace output. Document callback threading and blocking behavior.

**Exit:** in-memory end-to-end rule flow runs using synthetic scenes; callbacks can be tested with no camera/models; close is idempotent.

### Phase 4 — Perception adapter foundation

Implement frame input/adapter protocol, capability registry, scene-delta merger, adapter scheduling, timestamp propagation, and fake adapter. Specify track association boundaries.

**Exit:** adapters remain optional imports; partial adapter failure is represented and visible; stale and absent observations remain distinct.

### Phase 5 — MediaPipe Tasks adapters

Add one task at a time (initial candidates: hand, face, pose). Pin compatible MediaPipe versions; define model manifest/download path, checksums, licenses, and user-controlled storage. Map outputs into documented scene types; do not claim face identity recognition.

**Exit:** per-adapter integration suite covers known fixtures and lifecycle; no implicit model fetch during import; CPU path supported. Document supported platforms and observed model limitations.

### Phase 6 — Local instruction parser and llama.cpp

Add the runtime interface and llama.cpp implementation; define model revision, GGUF provenance/checksum, context/token limits, grammar or constrained JSON strategy, timeout, cancellation, and CPU thread configuration. The parser emits only schema-shaped JSON. Add parser correction loop with bounded retries and clear error returns.

**Exit:** parser can run fully offline after explicit model setup; malformed/unsupported output is rejected; no `eval`/`exec`, generated source, or remote API exists in the path. Measure actual CPU latency and memory before setting claims.

### Phase 7 — Visualization, observability, and expansion

Add overlays, structured traces, rule explanation, and profiling tools. Expand object detection/tracking, action recognition, scene relations, and cross-module fusion only after capability and license contracts are in place.

**Exit:** debug outputs are optional and do not change evaluation; each adapter declares capabilities, provenance, performance, and limitations; end-to-end examples use explicitly identified model assets.

## Cross-phase work

- Maintain dependency/license inventory and software bill of materials for releases.
- Add platform-specific install documentation for Python 3.11 and native wheels.
- Use versioned test fixtures, fake time, and offline CI.
- Define deprecation and schema migration policy before publishing a stable API.
- Track performance measurements (perception, parsing, rule evaluation, end-to-end) on named hardware and pinned models; avoid universal throughput promises.

## Proposed initial dependency groups

Core runtime: `numpy`, `pydantic`; image I/O/overlay: `opencv-python` (or a deliberate headless choice); optional perception: `mediapipe`; optional local parser: `llama-cpp-python`; development: `pytest` plus type/lint/format tooling selected in Phase 0. Exact versions and extras remain undecided because the repository has no manifest and compatibility has not been exercised. Avoid making heavyweight runtime dependencies mandatory for rule-only use if packaging supports clean extras.

## Risks, mitigations, and open decisions

| Risk | Consequence | Mitigation / decision gate |
|---|---|---|
| 135M instruction model may not reliably produce compositional, strict JSON | Invalid rules or ambiguous interpretation | Benchmark representative prompt set; constrained decoding if supported; strict validation; bounded retry; actionable rejection; never infer unsupported constructs |
| Intent is underspecified (e.g. “near”, “raises hand”, “person”) | Misleading events | Require thresholds/units or documented defaults; surface assumptions in compiled plan; include capability-specific semantic checks |
| Model/runtime artifacts have distinct licenses | Redistribution or downstream compliance problems | Per-artifact manifest and review; no weights bundled by default; model-specific installation |
| Native dependency and wheel availability varies by OS/Python | Install failures | Validate exact Python 3.11/platform matrix; optional extras; document supported combinations; keep core lightweight |
| MediaPipe Tasks APIs/models evolve | Adapter breakage or changed landmark semantics | Pin compatible versions and model revisions; adapter contract tests; record source/model versions |
| Cross-module IDs are not naturally aligned | Rules combine unrelated hands/faces/people | Separate association module with confidence/provenance; do not imply identity from spatial proximity alone |
| Temporal semantics depend on frame cadence and clock | False duration/sequence events | Monotonic timestamps, bounded state, gap/reset policies, fake-clock tests, explicit event edge/repeat policy |
| CPU inference can be slow and contend with video processing | Latency, dropped frames, poor UX | Profile on named hardware; configure thread budget; asynchronous scheduling only with explicit ordering/backpressure policy |
| Model confidence scores are not calibrated across adapters | Threshold inconsistency | Preserve source/confidence provenance; avoid cross-model comparisons unless calibrated |
| Callback blocks or raises | Pipeline stalls or loses downstream events | Document synchronous default; isolate exceptions; consider queued dispatch with bounded queue and observable overflow |
| Privacy-sensitive video and derived landmarks | Exposure through logs or persistence | No frame logging by default; local processing; explicit retention/export; document callback access |

## Not yet decided

- Project distribution name and package import name finalization.
- Which optional object detection backend is acceptable given licensing goals.
- Whether the scene schema is public JSON-only or supports binary mask references.
- Stable default policy for callback execution and asynchronous processing.
- Exact GGUF variant/quantization and performance target hardware.
- Whether automatic downloads are supported at all; any such feature must be opt-in, verified, and allow offline provisioning.

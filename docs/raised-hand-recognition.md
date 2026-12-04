# Deterministic raised-hand recognition

Phase 10.3 adds provider-independent recognition over the existing UVL body
pose observations. It reuses `SceneState`, each body `Entity`/`Observation`,
and the pose landmarks emitted by the MediaPipe PoseLandmarker or Holistic
adapter. It does not run a second detector or use hand detections to infer
raised arms.

## Inputs and geometry

Only `pose_33` observations tagged `coordinate_space="normalized_image"` are
supported. UVL's canonical named landmarks are used directly:

| Anatomical side | Wrist | Shoulder |
|---|---|---|
| Left | `left_wrist` | `left_shoulder` |
| Right | `right_wrist` | `right_shoulder` |

These identifiers refer to the person's anatomical sides as supplied by the
pose topology. The recognizer does not infer sides from screen x position,
mirror the input, or use a separately detected hand. For each side it computes
`vertical_difference = shoulder.y - wrist.y`; positive values mean the wrist
is higher in the normalized image because image y increases downward. A side
is `MATCH` (raised) when that difference is at least **0.05**, i.e. 5% of image
height. A reliable side below that margin is `NO_MATCH` (not raised). Elbow
position is not used, so bent arms are eligible.

Per-landmark confidence and visibility are each required to be at least **0.5**
when supplied. If neither is supplied, quality is unknown and the side remains
`UNKNOWN`. These defaults are explicit and configurable in
`RaisedHandRecognizerConfig`; the existing codebase had no provider-independent
pose quality recognizer or vertical-margin convention to reuse. The defaults
are initial deterministic operating thresholds, not values validated against
labelled real-world data. Landmark presence is retained in the evidence but is
not substituted for confidence or visibility.

No 3D z value is mixed into the normalized 2D vertical comparison. Each
`RaisedHandSideResult` retains the evaluated wrist and shoulder values, source
quality fields, vertical difference when valid, required margin, and reason
codes. Reasons include missing points/quality, low confidence/visibility,
invalid coordinates, unsupported topology/coordinate space, and ambiguous
geometry.

## Overall results and UNKNOWN aggregation

Each side is independently `MATCH`, `NO_MATCH`, or `UNKNOWN`. The overall
classification is:

| Left side | Right side | Classification |
|---|---|---|
| MATCH | NO_MATCH | LEFT |
| NO_MATCH | MATCH | RIGHT |
| MATCH | MATCH | BOTH |
| NO_MATCH | NO_MATCH | NONE |
| Any unresolved combination | | UNKNOWN |

When either side is unknown, the exact overall classification remains
`UNKNOWN`. The result also carries a separate candidate status for each rule
label. These preserve decisive cases: `BOTH` is definitively `NO_MATCH` if
either side is already `NO_MATCH`, even if the other is unknown; `NONE` is
definitively `NO_MATCH` if either side is already `MATCH`. Other candidate
outcomes remain unknown unless both required facts are known. `NONE` has an
overall status of `NO_MATCH` for “any hand raised”, while its `NONE` rule
candidate has status `MATCH`.

This recognizes the current pose only. It does not determine whether an arm
has just moved upward, smooth results across time, classify arm posture, or
interpret person-object interactions.

## Multiple people and identity

Every body observation is evaluated separately. Wrist and shoulder landmarks
are read only from that same observation; the recognizer verifies that the
provided entity and observation IDs match. The result preserves the body
entity ID, optional existing tracking ID, and `Frame.stream_id`. It never
creates or replaces an ID. When the existing UVL IoU association assigns a
tracking ID, that existing value is retained; when a native provider ID is
missing, the recognizer result keeps it null.

## Capability, rules, and configuration

Enable pose-based recognition explicitly with `raised_hand_recognition=True`
and a pose-capable module. The derived capability is
`body.raised_hands`; it is available only when recognition is enabled and a
registered provider supplies `body.landmarks`. MediaPipe remains optional,
lazy-loaded, and uses only an explicitly supplied local model.

The closed `RAISED_HAND_IS` rule accepts `LEFT`, `RIGHT`, `BOTH`, or `NONE` on
`entity_type="body"`:

```python
import universal_vision as uv

vision = uv.create(config={
    "rule": {"rule_id": "both_hands", "condition": {
        "kind": "CONDITION", "operator": "RAISED_HAND_IS",
        "entity_type": "body", "value": "BOTH",
    }},
    "modules": ["body"],
    "pose_model_path": "models/pose_landmarker_lite.task",
    "raised_hand_recognition": True,
})
```

The language compiler uses the same typed rule schema and validates the
`body.raised_hands` capability. No generated code is executed. A rule
evaluates true only when the corresponding candidate status is `MATCH`; an
unknown candidate is false for boolean rule evaluation but remains recorded as
UNKNOWN in the scene result.

## Local video example

```powershell
python examples/raised_hand_recognition.py input.mp4 `
  --model models/pose_landmarker_lite.task `
  --jsonl output.raised-hands.jsonl
```

The fitted preview overlays the person box and pose skeleton and displays
tracking ID, each side's status, overall classification/status, timestamp, and
FPS. `--jsonl` writes one per-person recognition result for each frame with a
body observation. It contains IDs as observed/assigned by UVL, the stream ID,
side evidence, thresholds, and candidate rule statuses.

## Limitations

- No labelled real-video evaluation was run for Phase 10.3; synthetic geometry
  tests establish deterministic behavior only, not real-world accuracy.
- Fixed normalized vertical margin can be sensitive to camera angle, torso
  lean, perspective, crop, and pose-estimator errors.
- The quality defaults and 5%-height margin need validation against labelled
  examples before being treated as accuracy-tuned thresholds.
- Only named `pose_33` normalized-image landmarks are supported. World-space
  coordinates and other pose topologies remain unsupported.
- Recognition is frame-local; there is no temporal stabilization or motion
  classification.

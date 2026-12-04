# Deterministic static hand gestures

UVL Phase 10.2 recognizes three static hand poses from the existing
provider-independent `HandFeatureRecognitionResult`. It does not run another
landmark detector or recognizer. `HandGestureRecognizer` compares the five
existing finger states against closed, typed definitions and emits one frozen
`HandGestureRecognitionResult` per hand and candidate gesture.

## Supported definitions

| Gesture | Required states | Ignored fingers |
|---|---|---|
| `PEACE_SIGN` | index EXTENDED, middle EXTENDED, ring FOLDED, pinky FOLDED | thumb |
| `POINTING` | index EXTENDED, middle FOLDED, ring FOLDED, pinky FOLDED | thumb |
| `OPEN_PALM` | thumb, index, middle, ring, pinky all EXTENDED | none |

The thumb is omitted from peace-sign and pointing requirements. Its actual
state is preserved in source feature metadata when available; it is never
rewritten to a known state. `OPEN_PALM` requires all five features.

## Status behavior

- `MATCH`: every required finger is present and equals its required state.
- `NO_MATCH`: at least one known required state contradicts the candidate.
- `UNKNOWN`: the topology is unsupported, a required feature is absent, or
  evidence for a required state is `UNKNOWN` without a known contradiction.

An unknown or absent required state never counts as a match. Each result
includes the hand entity ID, optional tracking and stream IDs, handedness,
required states, explicitly ignored fingers, matched and unmet conditions,
reason when uncertain, and source feature metadata. No identity, handedness,
confidence, or state is fabricated. Hands and their candidate results are
evaluated independently.

## Enable recognition

With the public config API, enable the base finger recognizer and static
gesture layer alongside a hand-landmark module:

```python
import universal_vision as uv

vision = uv.create(config={
    "instruction": "Recognize a peace sign",
    "modules": ["hands"],
    "hand_model_path": "models/hand_landmarker.task",
    "hand_static_gestures": True,
})
```

The gesture opt-in also enables finger-state recognition if it was not already
enabled. A rule uses the existing closed `GESTURE_IS` predicate, for example:

```python
{
    "kind": "CONDITION",
    "operator": "GESTURE_IS",
    "entity_type": "hand",
    "value": "PEACE_SIGN",
}
```

For hands, rule validation accepts only `PEACE_SIGN`, `POINTING`, and
`OPEN_PALM`. Evaluation requires that candidate's emitted status to be
`MATCH`; `NO_MATCH` and `UNKNOWN` both evaluate false. The natural-language
compiler requires the `hands.static_gestures` capability and uses its existing
validated JSON rule path. It does not execute generated code. The capability
is exposed only when static gesture recognition and a compatible hand landmark
backend are configured.

## Validation example and JSONL

The existing fitted preview panel shows handedness, tracking ID, all five
finger states, candidate status, each candidate's required states, and ignored
fingers. The original finger-state log is still written as before. Add an
optional gesture result destination to write the per-hand/per-frame candidates:

```powershell
python examples/hand_finger_states.py input.mp4 `
  --model models/hand_landmarker.task `
  --gesture-jsonl output.gestures.jsonl
```

The gesture JSONL includes frame/timestamp, entity/tracking/stream identifiers,
handedness, source finger states, and full typed result records. Missing
tracking IDs are serialized as null.

## Deliberately deferred

Closed-fist recognition remains disabled because current thumb results are not
reliable enough to distinguish a fist from poses with an extended thumb.
Pinch requires validated fingertip-proximity geometry. Neither is advertised
as a production capability. Temporal gestures, hand movement, body interaction,
learned classifiers, and combined gestures are also outside this phase.

These definitions are deterministic rule patterns over existing finger-state
outputs, not a labelled-video accuracy claim. Ambiguous or unrecognized finger
states remain visible as `UNKNOWN`; accuracy on real-world views has not been
evaluated with labelled gesture data.

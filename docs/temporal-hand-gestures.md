# Temporal hand gesture recognition

Phase 10.4 adds a provider-independent state machine over the existing
`HandGestureRecognitionResult` values. The existing hand detector,
`HandFeatureRecognizer`, `HandGestureRecognizer`, and `hand_21` topology remain
the only perception and static-recognition path. Temporal recognition is
explicitly opt-in with `hand_temporal_gestures=True` and supports only
`PEACE_SIGN`, `POINTING`, and `OPEN_PALM`.

## Candidate interpretation

Every observed hand must supply one static result for each of the three
supported candidates:

- Exactly one `MATCH`, with the other candidates `NO_MATCH`, is that gesture.
- All three `NO_MATCH` results mean known `NO_GESTURE`.
- Any `UNKNOWN`, more than one `MATCH`, or an incomplete candidate set means
  `UNKNOWN`.

UNKNOWN never becomes neutral. The temporal result retains all source static
results and their feature metadata.

## Debounce and hold timing

The provisional defaults are **3 consecutive observations**, **1.0 second**
hold duration, and **0.5 second** maximum observation gap. They are configurable
through `TemporalHandGestureConfig` / `temporal_hand_gesture_config` and are not
accuracy-validated.

The candidate start timestamp is the first observation in a qualifying run;
confirmation timestamp is the observation that reaches the count. A hold clock
starts at confirmation, uses increasing source timestamps in seconds, and emits
one `GESTURE_HELD` event at the first observation meeting the duration. It does
not assume fixed frame rate. Repeated or out-of-order timestamps interrupt and
discard continuity. A gap greater than the configured maximum also interrupts
the active hand state. Missing detections in a processed frame interrupt that
track immediately.

Known neutral ends the active gesture with `GESTURE_ENDED`. An unknown result,
missing hand, long timestamp gap, duplicate/out-of-order timestamp, explicit
reset, or stream end produces `GESTURE_INTERRUPTED` with a reason code. An
interruption is not a normal release. A pending candidate that changes resets
its consecutive count. A confirmed gesture changes only after the new gesture
passes debounce; the event order is the single `GESTURE_CHANGED` at
confirmation, without an intermediate ended event. Neutral-to-gesture produces
`GESTURE_STARTED`.

Within a temporal frame, interruptions for timestamp or missing-hand conditions
are emitted first, followed by per-hand gesture events in sorted
`(stream_id, tracking_id)` order. `VisionEngine` dispatches matching rule events
before temporal events produced by that same frame.

## Identity and lifecycle

State is keyed by `(stream_id, tracking_id)`, never by a fabricated identity or
the per-frame `hand_id`. Entity IDs remain in results/events as the current
frame's entity reference. If stream or tracking identity is missing, the frame
gets a stateless diagnostic result and cannot establish cross-frame continuity.
Different hands and streams have independent state. A replaced tracking ID
starts fresh; the prior active track is interrupted as `HAND_NOT_DETECTED`.
If two distinct per-frame entities claim the same stream/tracking key in one
frame, both are reported statelessly with `TRACKING_ID_COLLISION`; their static
candidate results are never combined.

`Vision.reset_stream(stream_id)` interrupts and clears that stream. Session
shutdown emits `STREAM_ENDED` interruptions for active/pending states and
releases temporal state. `GESTURE_HELD` and other lifecycle events are emitted
through the existing `Vision.on(event_name, callback)` event callback system.
Each hand observation also includes `temporal_gesture_recognition`, with
current/pending state, timing, hold status, source results, and events.

## Rules and capabilities

The opt-in capability is `hands.temporal_gestures`, available only when the
existing hand landmark and static gesture recognizers are enabled. Closed rule
operators are:

- `HAND_GESTURE_STABLE` with one supported label.
- Existing `HOLD_FOR` wrapping `HAND_GESTURE_STABLE` for a requested duration.
- `HAND_GESTURE_CHANGED` with `FROM->TO`.
- `HAND_GESTURE_ENDED` with a supported label.
- `HAND_GESTURE_INTERRUPTED` with `ANY` or a supported reason code.

Rules consume standardized scene results through the existing evaluator.
Missing-hand interruptions with no corresponding hand observation are
available as callback events, not as a hand-entity predicate for that absent
frame. Strict rule/capability validation remains in force.

## Example

```powershell
python examples/temporal_hand_gestures.py input.mp4 `
  --model models/hand_landmarker.task `
  --stable-observations 3 `
  --hold-seconds 1.0 `
  --max-gap-seconds 0.5 `
  --jsonl output.temporal-gestures.jsonl
```

The existing fitted preview shows the hand/finger states, static gesture,
pending candidate, confirmed gesture, hold duration, tracking ID, source
timestamp, FPS, and current-frame events. JSONL records per-hand snapshots and
callback events.

## Limitations

This is temporal recognition over observed frames, not a new perception model.
It does not add a detector, tracker, learned model, or motion classifier. The
provisional debounce, hold, and gap defaults need evaluation on labelled videos.
No real-video temporal accuracy claim is made. A missed detection or UNKNOWN
observation interrupts continuity by design; the recognizer does not bridge
those gaps or infer what happened while the hand was unobserved.

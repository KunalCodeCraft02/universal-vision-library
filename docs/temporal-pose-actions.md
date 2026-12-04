# Temporal pose actions

`RaisedHandRecognizer` classifies each anatomical side from standardized `pose_33` wrist and shoulder landmarks. Its `MATCH`, `NO_MATCH`, and `UNKNOWN` outputs describe the configured raised-hand threshold. `TemporalPoseActionRecognizer` consumes those results; it does not detect poses, infer landmarks, or track people.

Temporal actions are opt-in with `temporal_pose_actions: true` and capability `body.temporal_pose_actions`. The default debounce is three consecutive observations and the maximum gap is 0.5 seconds. Both are provisional operating defaults, not accuracy-validated values. `TemporalPoseActionConfig` accepts strict positive finite thresholds.

Each tracked person has independent left and right state machines, keyed by stream and tracking ID. The first stable state establishes a baseline and does not emit an action. Only a later, debounced transition emits `RAISING_HAND` or `LOWERING_HAND`. Events include the side and source metadata and are dispatched through `Vision.on(...)`. Use rule operator `POSE_ACTION`, with `value` `RAISING_HAND` or `LOWERING_HAND` and optional `attribute` `LEFT` or `RIGHT`.

`NO_MATCH` means the wrist does not meet the configured raised-hand condition. `LOWERING_HAND` is a confirmed transition out of the detected raised state; it does not prove the arm has reached a resting position. These events report threshold-state transitions, not a reconstruction of the complete physical arm trajectory.

`UNKNOWN`, missing identity, disappearance, collision, timestamp discontinuity, stream end, and explicit reset break continuity. A reliable observation after an interruption starts a new baseline. Timestamps must be monotonic within a stream; repeated and earlier timestamps interrupt state. The maximum gap is measured between source timestamps, so the recognizer makes no fixed-FPS assumption.

This phase supports raising and lowering only. It does not recognize waving or other activities. Synthetic tests verify state-machine behavior; they do not establish action accuracy on real video.

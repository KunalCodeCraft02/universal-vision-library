# Deterministic rule language

Rules are strict JSON-compatible Pydantic `RuleDefinition` values. `compile_rule`
validates the definition and converts it to immutable typed AST nodes. Unknown
fields, unknown operators, malformed logical nodes, invalid time windows, and
invalid predicate parameters are rejected. Rule content is never interpreted
as Python.

```json
{
  "rule_id": "person-waves",
  "subject_type": "person",
  "confidence_threshold": 0.65,
  "event_name": "wave_detected",
  "condition": {
    "kind": "ALL",
    "children": [
      {
        "kind": "CONDITION",
        "operator": "GESTURE_IS",
        "entity_type": "hand",
        "value": "wave",
        "confidence_threshold": 0.7
      },
      {
        "kind": "NOT",
        "child": {
          "kind": "CONDITION",
          "operator": "MOVEMENT_IS",
          "entity_type": "body",
          "value": "running"
        }
      }
    ]
  }
}
```

Supported predicate operators:

- `EQUALS`, `GREATER_THAN`, `LESS_THAN` compare a named `attribute` against `value`.
- `GESTURE_IS`, `POSE_IS`, `MOVEMENT_IS` compare `gesture`, `pose`, or `movement` attributes (or the explicitly supplied `attribute`).
- `ANGLE_BETWEEN` reads a named angle attribute in degrees and uses inclusive `minimum`/`maximum` bounds.
- `POSITION_INSIDE`, `POSITION_OUTSIDE` compare an entity's normalized bounding-box center with `region: [x_min, y_min, x_max, y_max]`.
- `DISTANCE_BELOW`, `DISTANCE_ABOVE` compare the nearest normalized image-plane distance between bounding-box centers of `entity_type` and `other_entity_type` with `minimum`.
- `ENTITY_PRESENT` checks an observed entity of the selected type.
- `COUNT_EQUALS`, `COUNT_GREATER_THAN`, `COUNT_LESS_THAN` compare the count of observed entities of the selected type with integer `value`.
- `RELATIONSHIP_IS` checks an explicit scene relationship from the selected entity type to `other_entity_type`, with `value` set to a `RelationshipType`.

Logical nodes are `ALL`/`ANY` with a non-empty `children` array and `NOT` with one `child`.

Temporal nodes wrap conditions with `HOLD_FOR` (`duration_seconds`), `WITHIN`
(`duration_seconds`), `COOLDOWN` (`duration_seconds`), `RISING_EDGE`, or
`FALLING_EDGE`; `SEQUENCE` accepts at least two ordered `steps` and a
`timeout_seconds`. Durations are seconds on the scene's monotonic timestamp
clock. Default event triggering is a rising edge of the complete rule result.

Confidence thresholds apply to standardized observation confidence. A missing
entity/observation makes a positive predicate false. Hold state resets when its
child is false, including when required observations are missing. Subject rules
are isolated by `tracking_id`, falling back to snapshot entity ID. Related parts
can be associated to a subject through explicit `PART_OF` relationships.

The evaluator reports `RuleResult` values with rule ID, subject scope, matched
entity evidence, trigger status, and per-node debug decisions. The current
engine evaluates one scene snapshot per call; it does not infer any of the
attributes above.

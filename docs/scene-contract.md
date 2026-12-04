# Scene contract (schema 1.0)

`Entity` identifies an entity within one scene snapshot. `tracking_id` is
optional and backend/session scoped. `Observation` records the entity ID,
source, confidence, timestamp, optional normalized image bounding box,
landmarks, and adapter-defined scalar/JSON attributes. Coordinates `x`, `y`,
and bounding-box edges are normalized to the image and constrained to `[0, 1]`.
Landmark `z` is retained as a finite adapter value and is not assumed to be
metric depth.

`SceneState` is immutable and requires unique entity IDs. Every observation
must refer to an entity in the snapshot and share its timestamp. Relationships
must refer to two distinct entities present in that same snapshot. Missing
observations are not interpreted as negative detections.

"""A rule combining hand and face entities without model-generated code."""

import universal_vision as uv

rule = {
    "rule_id": "hand_and_face_present",
    "event_name": "scene_ready",
    "condition": {
        "kind": "ALL",
        "children": [
            {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
            {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "face"},
        ],
    },
}
config = uv.VisionConfig(rule=rule, modules=("hands", "face"), processing_hz=10)
vision = uv.create(config=config)
vision.on("scene_ready", lambda event: print("Both detections present", event.entity_ids))
vision.preview()

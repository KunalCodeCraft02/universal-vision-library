"""Run a declarative rule without using the local language model."""

import universal_vision as uv

rule = {
    "rule_id": "hand_present",
    "event_name": "hand_seen",
    "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
}
vision = uv.create(rule=rule, source=uv.Camera(camera_index=0))
vision.on("hand_seen", lambda event: print(event.name, event.entity_ids))
vision.start()

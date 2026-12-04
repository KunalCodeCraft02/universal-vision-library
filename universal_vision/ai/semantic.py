"""Semantic checks connecting declarative rules to explicitly available features."""

from dataclasses import dataclass
import re

from universal_vision.ai.capabilities import CapabilityRegistry, entity_feature
from universal_vision.ai.models import InstructionResponse, PerceptionModule
from universal_vision.core.exceptions import UnsupportedInstructionError
from universal_vision.rules.schema import ConditionDefinition, ConditionKind, RuleDefinition, RuleOperator
from universal_vision.scene.entities import EntityType
from universal_vision.scene.relationships import RelationshipType


@dataclass(frozen=True)
class SemanticReport:
    required_features: frozenset[str]
    required_entities: frozenset[EntityType]
    temporal_requirements: frozenset[str]


_ATTRIBUTE_FEATURES = {
    EntityType.HAND: {
        "gesture": "hands.gesture_classification", "finger_states": "hands.finger_states",
        "handedness": "hands.handedness", "orientation": "hands.orientation",
    },
    EntityType.FACE: {
        "eye_state": "face.eye_state", "mouth_state": "face.mouth_state",
        "head_direction": "face.head_direction", "blendshapes": "face.blendshape_classification",
    },
    EntityType.BODY: {
        "pose": "body.pose_classification", "posture": "body.posture_classification",
        "arm_position": "body.arm_position", "leg_position": "body.leg_position",
        "movement": "body.movement_classification", "joint_angle": "body.joint_angles",
        "angle": "body.joint_angles",
    },
    EntityType.PERSON: {
        "pose": "body.pose_classification", "posture": "body.posture_classification",
        "arm_position": "body.arm_position", "leg_position": "body.leg_position",
        "movement": "body.movement_classification", "joint_angle": "body.joint_angles",
    },
    EntityType.OBJECT: {
        "class": "objects.classification", "label": "objects.classification",
        "movement": "objects.movement", "position": "objects.bounding_box",
    },
}

_OPERATOR_FEATURES = {
    RuleOperator.POSE_IS: "body.pose_classification",
    RuleOperator.MOVEMENT_IS: "body.movement_classification",
    RuleOperator.TRACKED_ENTITY_PRESENT: "hands.tracking",
    RuleOperator.FINGER_STATE_IS: "hands.finger_states",
    RuleOperator.RAISED_HAND_IS: "body.raised_hands",
    RuleOperator.POSE_ACTION: "body.temporal_pose_actions",
    RuleOperator.HAND_GESTURE_STABLE: "hands.temporal_gestures",
    RuleOperator.HAND_GESTURE_CHANGED: "hands.temporal_gestures",
    RuleOperator.HAND_GESTURE_ENDED: "hands.temporal_gestures",
    RuleOperator.HAND_GESTURE_INTERRUPTED: "hands.temporal_gestures",
    RuleOperator.HAND_MOTION_IS: "hands.temporal_motion",
}


def inspect_rule(condition: ConditionDefinition, subject_type: EntityType | None = None) -> SemanticReport:
    features: set[str] = set()
    entities: set[EntityType] = set()
    temporal: set[str] = set()
    if subject_type is not None:
        entities.add(subject_type)
        feature = entity_feature(subject_type)
        if feature:
            features.add(feature)

    def visit(node: ConditionDefinition) -> None:
        if node.kind == ConditionKind.CONDITION:
            op = node.operator
            types = {item for item in (node.entity_type, node.other_entity_type) if item is not None}
            entities.update(types)
            for entity_type in types:
                feature = entity_feature(entity_type)
                if feature:
                    features.add(feature)
            if op in _OPERATOR_FEATURES:
                feature = _OPERATOR_FEATURES[op]
                if op == RuleOperator.TRACKED_ENTITY_PRESENT:
                    feature = {
                        EntityType.HAND: "hands.tracking", EntityType.FACE: "face.tracking",
                        EntityType.BODY: "body.tracking", EntityType.PERSON: "body.tracking",
                        EntityType.OBJECT: "objects.tracking", EntityType.UNKNOWN: "unknown.tracking",
                    }[node.entity_type]
                features.add(feature)
            if op == RuleOperator.GESTURE_IS:
                features.add("hands.static_gestures" if node.entity_type == EntityType.HAND
                             else "hands.gesture_classification")
            if op in {RuleOperator.POSITION_INSIDE, RuleOperator.POSITION_OUTSIDE,
                      RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE}:
                for entity_type in types:
                    features.add(_box_feature(entity_type))
            if op == RuleOperator.ANGLE_BETWEEN and node.entity_type is not None:
                features.add(_ATTRIBUTE_FEATURES.get(node.entity_type, {}).get(node.attribute, _generic_attribute_feature(node.entity_type, node.attribute)))
            if op in {RuleOperator.EQUALS, RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN} and node.entity_type is not None:
                feature = ("objects.classification" if node.entity_type == EntityType.OBJECT
                           and node.attribute in {"class", "label"} else
                           _ATTRIBUTE_FEATURES.get(node.entity_type, {}).get(node.attribute))
                if feature is None:
                    feature = _generic_attribute_feature(node.entity_type, node.attribute)
                features.add(feature)
            if op == RuleOperator.RELATIONSHIP_IS:
                relationship = str(node.value)
                try:
                    RelationshipType(relationship)
                except ValueError as exc:
                    raise UnsupportedInstructionError(f"Unsupported relationship type {relationship!r}") from exc
                features.add(f"relationships.{relationship}")
        if node.kind in {ConditionKind.HOLD_FOR, ConditionKind.WITHIN, ConditionKind.COOLDOWN,
                         ConditionKind.RISING_EDGE, ConditionKind.FALLING_EDGE, ConditionKind.SEQUENCE}:
            temporal.add(node.kind.value)
        for child in node.children:
            visit(child)
        if node.child is not None:
            visit(node.child)
        for step in node.steps:
            visit(step)

    visit(condition)
    return SemanticReport(frozenset(features), frozenset(entities), frozenset(temporal))


def validate_response(response: InstructionResponse, capabilities: CapabilityRegistry,
                      instruction: str | None = None) -> SemanticReport:
    """Ensure declarations match the rule and every referenced feature is available."""
    if response.rule is None:
        report = SemanticReport(frozenset(response.requested_features), frozenset(response.required_entities),
                                frozenset(response.temporal_requirements))
    else:
        report = inspect_rule(response.rule.condition, response.rule.subject_type)
        intent_features = requested_output_features(instruction or "")
        required_features = report.required_features | intent_features
        missing_declarations = required_features - set(response.requested_features)
        extra_declarations = set(response.requested_features) - required_features
        if missing_declarations or extra_declarations:
            details = []
            if missing_declarations:
                details.append("omitted: " + ", ".join(sorted(missing_declarations)))
            if extra_declarations:
                details.append("unneeded: " + ", ".join(sorted(extra_declarations)))
            raise UnsupportedInstructionError(
                "Rule feature declarations must match its AST (" + "; ".join(details) + ")"
            )
        if report.required_entities != set(response.required_entities):
            expected = ", ".join(sorted(item.value for item in report.required_entities)) or "none"
            raise UnsupportedInstructionError(f"Required entity declaration mismatch; rule requires: {expected}")
        if report.temporal_requirements != set(response.temporal_requirements):
            raise UnsupportedInstructionError("Temporal requirement declaration does not match the rule AST")

        report = SemanticReport(frozenset(required_features), report.required_entities, report.temporal_requirements)

    missing = sorted(feature for feature in report.required_features if not capabilities.has(feature))
    if missing:
        raise UnsupportedInstructionError("Unsupported perception capabilities: " + ", ".join(missing))
    expected_modules = {CapabilityRegistry.module_for_feature(feature) for feature in response.requested_features}
    declared_modules = set(response.required_modules)
    if expected_modules != declared_modules:
        missing_modules = expected_modules - declared_modules
        extra_modules = declared_modules - expected_modules
        details = []
        if missing_modules:
            details.append("missing " + ", ".join(sorted(item.value for item in missing_modules)))
        if extra_modules:
            details.append("unneeded " + ", ".join(sorted(item.value for item in extra_modules)))
        raise UnsupportedInstructionError("Perception module declaration mismatch: " + "; ".join(details))
    return report


def requested_output_features(instruction: str) -> frozenset[str]:
    """Resolve explicit requested output modalities not represented by predicates.

    These are additive requirements only when the instruction names them directly;
    they do not invent a rule condition or relax capability checks.
    """
    text = re.sub(r"\s+", " ", instruction.casefold())
    features: set[str] = set()
    if any(word in text for word in ("landmark", "keypoint", "key point", "skeleton", "joint")):
        if re.search(r"\b(hand|hands)\b", text):
            features.add("hands.landmarks")
        elif re.search(r"\b(face|faces)\b", text):
            features.add("face.landmarks")
        elif re.search(r"\b(body|person|people|pose|skeleton|joint)\b", text):
            features.add("body.landmarks")
    if re.search(r"\bfull[- ]body poses?\b", text):
        features.add("body.landmarks")
    if (any(word in text for word in ("track", "tracking", "persistent id", "stable id", "identit"))
            or re.search(r"\bids?\b", text)):
        if re.search(r"\b(hand|hands)\b", text):
            features.add("hands.tracking")
        if re.search(r"\b(face|faces)\b", text):
            features.add("face.tracking")
        if (re.search(r"\b(body|person|people|pose)\b", text)
                and not (re.search(r"\b(hand|hands)\b", text)
                         and re.search(r"\bperson(?:'s|s')\s+(?:left\s+and\s+right\s+)?hands?\b", text))):
            features.add("body.tracking")
        if EntityType.OBJECT in _ordered_entity_mentions(text):
            features.add("objects.tracking")
    if any(word in text for word in ("classify", "classification", "object class", "object label")):
        if re.search(r"\b(object|objects|car|cars|bottle|bottles|vehicle|vehicles|cup|book|bicycle)\b", text):
            features.add("objects.classification")
    return frozenset(features)


_OBJECT_CLASSES = ("bicycle", "motorcycle", "airplane", "bus", "train", "truck", "boat",
                   "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
                   "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
                   "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase",
                   "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
                   "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
                   "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
                   "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
                   "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
                   "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
                   "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
                   "scissors", "teddy bear", "hair drier", "toothbrush", "car", "vehicle")


def enforce_explicit_intent(rule: RuleDefinition, instruction: str) -> RuleDefinition:
    """Reject lossy model simplifications and normalize explicit, closed-vocabulary intent."""
    text = re.sub(r"\s+", " ", instruction.casefold())
    condition = rule.condition
    tracked_types: tuple[EntityType, ...] = ()

    # The order of named entities in an explicit sequence is part of its meaning.
    if condition.kind == ConditionKind.SEQUENCE:
        mentions = _ordered_entity_mentions(text)
        if len(mentions) >= 2:
            # Sequence steps may contain filtered predicates (for example an
            # object class comparison), not only bare ENTITY_PRESENT nodes.
            # Index steps by their single referenced entity type and preserve
            # the full step object when reordering it.
            by_type: dict[EntityType, list[ConditionDefinition]] = {}
            for step in condition.steps:
                step_types = _condition_entity_types(step)
                if len(step_types) == 1:
                    entity = next(iter(step_types))
                    by_type.setdefault(entity, []).append(step)
            if len(mentions) != len(condition.steps) or any(not by_type.get(entity) for entity in mentions):
                raise UnsupportedInstructionError("Sequence AST does not preserve every named entity in the requested order")
            ordered_steps = tuple(by_type[entity].pop(0) for entity in mentions)
            condition = condition.model_copy(update={"steps": ordered_steps})

    # A tracking request has a distinct predicate: an untracked detection is not enough.
    if (re.search(r"\b(track|tracking|follow|monitor|persistent|stable ids?|identit\w*|across frames?|between frames?)\b", text)
            or re.search(r"\bids?\b", text)):
        tracked_types = _tracking_entity_types(text)
        if not tracked_types:
            raise UnsupportedInstructionError("Tracking intent is explicit but its entity type is ambiguous")
        predicates = []
        if EntityType.HAND in tracked_types and re.search(r"\b(left and right|right and left)\b", text):
            for side in ("left", "right"):
                predicates.append(ConditionDefinition(kind=ConditionKind.ALL, children=(
                    ConditionDefinition(kind=ConditionKind.CONDITION, operator=RuleOperator.EQUALS,
                        entity_type=EntityType.HAND, attribute="handedness", value=side),
                    ConditionDefinition(kind=ConditionKind.CONDITION, operator=RuleOperator.TRACKED_ENTITY_PRESENT,
                        entity_type=EntityType.HAND))))
        else:
            predicates.extend(ConditionDefinition(kind=ConditionKind.CONDITION,
                operator=RuleOperator.TRACKED_ENTITY_PRESENT, entity_type=entity) for entity in tracked_types)
        tracked_condition = predicates[0] if len(predicates) == 1 else ConditionDefinition(
            kind=ConditionKind.ALL, children=tuple(predicates))
        simple_entity_condition = (condition.kind == ConditionKind.CONDITION
            and condition.entity_type in tracked_types
            and condition.operator in {RuleOperator.ENTITY_PRESENT, RuleOperator.EQUALS}
            and (condition.operator == RuleOperator.ENTITY_PRESENT or condition.attribute in {
                "hand_present", "hands.hand_present", "hands.attributes.hands.hand_present",
                "body.bounding_box", "face.bounding_box"}))
        if simple_entity_condition:
            condition = tracked_condition
        elif condition != tracked_condition:
            condition = ConditionDefinition(kind=ConditionKind.ALL, children=(condition, tracked_condition))

    # Specific object nouns are represented as explicit class comparisons, never generic presence.
    # Conjunctions must remain conjunctions: "both cars and bottles" is not
    # equivalent to "cars or bottles". When the request explicitly says "or",
    # use ANY; otherwise keep every named class as a required condition.
    classes = _mentioned_object_classes(text)
    if classes:
        existing_classes = _object_class_values(condition)
        missing_classes = tuple(label for label in classes if label not in existing_classes)
        if missing_classes:
            as_objects = "as objects" in text
            generic_object_presence = (condition.kind == ConditionKind.CONDITION
                and condition.operator == RuleOperator.ENTITY_PRESENT
                and condition.entity_type in {EntityType.OBJECT, None})
            generic_as_object_presence = (as_objects and condition.kind == ConditionKind.CONDITION
                and condition.operator == RuleOperator.ENTITY_PRESENT
                and condition.entity_type in {EntityType.BODY, EntityType.PERSON, EntityType.OBJECT, None})
            model_authored_class_only = (condition.kind == ConditionKind.CONDITION
                and condition.operator == RuleOperator.EQUALS
                and condition.entity_type == EntityType.OBJECT and condition.attribute in {"class", "label"})
            if generic_object_presence or generic_as_object_presence or model_authored_class_only:
                # Build from the request, not from a possibly incomplete model
                # class choice. This also avoids replacing an earlier class with
                # only the last missing class in a multi-class request.
                requested_class_nodes = tuple(ConditionDefinition(kind=ConditionKind.CONDITION,
                    operator=RuleOperator.EQUALS, entity_type=EntityType.OBJECT,
                    attribute="class", value=label) for label in classes)
                class_kind = ConditionKind.ANY if re.search(r"\b(or|either)\b", text) else ConditionKind.ALL
                condition = (requested_class_nodes[0] if len(requested_class_nodes) == 1 else
                             ConditionDefinition(kind=class_kind, children=requested_class_nodes))
            elif condition.kind == ConditionKind.CONDITION and condition.operator == RuleOperator.ENTITY_PRESENT:
                class_node = _combine_object_classes(missing_classes, text)
                condition = ConditionDefinition(kind=ConditionKind.ALL, children=(condition, class_node))
            else:
                class_node = _combine_object_classes(missing_classes, text)
                condition = ConditionDefinition(kind=ConditionKind.ALL, children=(condition, class_node))

    # Keep every explicitly named entity in conjunctive detection requests.
    if (condition.kind == ConditionKind.CONDITION and condition.entity_type == EntityType.BODY
            and condition.operator == RuleOperator.EQUALS and condition.attribute == "body.bounding_box"
            and re.search(r"\bfull[- ]body poses?\b", text)):
        condition = ConditionDefinition(kind=ConditionKind.CONDITION, operator=RuleOperator.ENTITY_PRESENT,
                                        entity_type=EntityType.BODY)
    # Add any entity omitted by a simplified model response, even when another
    # filter (for example, an object-class predicate) already wrapped the rule
    # in ALL/ANY. This prevents a third entity from disappearing in a compound
    # request such as "a face, a hand, and a car".
    mentions = _conjunctive_entity_types(text)
    if "as objects" in text:
        # In this phrasing, people are explicitly requested through the object
        # detector's "person" class, not as a separate pose/body entity.
        mentions = tuple(entity for entity in mentions if entity != EntityType.BODY)
    if len(mentions) > 1:
        present_types = _condition_entity_types(condition)
        missing_types = tuple(entity for entity in mentions if entity not in present_types)
        if missing_types:
            missing_nodes = tuple(ConditionDefinition(kind=ConditionKind.CONDITION,
                operator=RuleOperator.ENTITY_PRESENT, entity_type=entity) for entity in missing_types)
            if condition.kind == ConditionKind.ALL:
                condition = condition.model_copy(update={"children": (*condition.children, *missing_nodes)})
            else:
                condition = ConditionDefinition(kind=ConditionKind.ALL, children=(condition, *missing_nodes))

    subject_types = _condition_entity_types(condition)
    independent_hand_tracks = (EntityType.HAND in tracked_types
        and re.search(r"\b(left and right|right and left)\b", text))
    subject_type = next(iter(subject_types)) if len(subject_types) == 1 and not independent_hand_tracks else None
    return rule.model_copy(update={"condition": condition, "subject_type": subject_type})


def _ordered_entity_mentions(text: str) -> list[EntityType]:
    object_terms = ["object", *_OBJECT_CLASSES]
    object_pattern = r"\b(?:" + "|".join(
        sorted((form for term in object_terms for form in _object_class_forms(term)),
               key=len, reverse=True)
    ) + r")\b"
    patterns = ((r"\b(hand|hands)\b", EntityType.HAND), (r"\b(face|faces)\b", EntityType.FACE),
                (r"\b(person|people|body|bodies)\b", EntityType.BODY),
                (object_pattern, EntityType.OBJECT))
    found = []
    for pattern, entity in patterns:
        found.extend((match.start(), entity) for match in re.finditer(pattern, text))
    return [entity for _, entity in sorted(found)]


def _tracking_entity_types(text: str) -> tuple[EntityType, ...]:
    mentions = _ordered_entity_mentions(text)
    if (EntityType.HAND in mentions and re.search(
            r"\bperson(?:'s|s')\s+(?:left\s+and\s+right\s+)?hands?\b", text)):
        mentions = [item for item in mentions if item != EntityType.BODY]
    return tuple(dict.fromkeys(mentions))


def _mentioned_object_classes(text: str) -> tuple[str, ...]:
    found = []
    for label in sorted(_OBJECT_CLASSES, key=len, reverse=True):
        pattern = r"(?<![\w])(?:" + "|".join(_object_class_forms(label)) + r")(?![\w])"
        for match in re.finditer(pattern, text):
            found.append((match.start(), label))
    labels = tuple(dict.fromkeys(label for _, label in sorted(found)))
    if "as objects" in text and re.search(r"\bpeople\b|\bperson\b", text):
        labels = ("person", *labels)
    return labels


def _object_class_forms(label: str) -> tuple[str, ...]:
    """Return common singular/plural forms for one closed-vocabulary class label."""
    words = label.split()
    last = words[-1]
    irregular = {"bus": "buses", "knife": "knives", "person": "people", "mouse": "mice"}
    if last in irregular:
        plural = irregular[last]
    elif len(last) > 1 and last.endswith("y") and last[-2] not in "aeiou":
        plural = last[:-1] + "ies"
    elif last.endswith(("s", "x", "z", "ch", "sh")):
        plural = last + "es"
    else:
        plural = last + "s"
    return tuple(dict.fromkeys((re.escape(label), re.escape(" ".join((*words[:-1], plural))))))


def _combine_object_classes(labels: tuple[str, ...], text: str) -> ConditionDefinition:
    nodes = tuple(ConditionDefinition(kind=ConditionKind.CONDITION, operator=RuleOperator.EQUALS,
        entity_type=EntityType.OBJECT, attribute="class", value=label) for label in labels)
    if len(nodes) == 1:
        return nodes[0]
    kind = ConditionKind.ANY if re.search(r"\b(or|either)\b", text) else ConditionKind.ALL
    return ConditionDefinition(kind=kind, children=nodes)


def _contains_object_class(node: ConditionDefinition) -> bool:
    return (node.kind == ConditionKind.CONDITION and node.entity_type == EntityType.OBJECT
            and node.attribute in {"class", "label"}) or any(
                _contains_object_class(child) for child in (*node.children, *node.steps)
            ) or (node.child is not None and _contains_object_class(node.child))


def _conjunctive_entity_types(text: str) -> tuple[EntityType, ...]:
    if not re.search(r"\b(and|both|each)\b", text) or re.search(r"\b(then|followed by|first .* second)\b", text):
        return ()
    mentioned = _ordered_entity_mentions(text)
    # In possessive constructions such as "a person's left and right hands",
    # the person is the owner of the requested hands, not a second detection
    # target. Preserve the hand filters without adding an unrelated body rule.
    if (EntityType.HAND in mentioned and re.search(
            r"\bperson(?:'s|s')\s+(?:left\s+and\s+right\s+)?hands?\b", text)):
        mentioned = [entity for entity in mentioned if entity != EntityType.BODY]
    return tuple(dict.fromkeys(mentioned))


def _condition_entity_types(node: ConditionDefinition) -> set[EntityType]:
    result = {value for value in (node.entity_type, node.other_entity_type) if value is not None}
    for child in (*node.children, *node.steps):
        result.update(_condition_entity_types(child))
    if node.child is not None:
        result.update(_condition_entity_types(node.child))
    return result


def deterministic_unsupported_cue(instruction: str, capabilities: CapabilityRegistry) -> str | None:
    """Conservative lexical guard prevents known unsupported phrases being simplified away."""
    text = re.sub(r"\s+", " ", instruction.casefold())
    raised_hand_phrases = (
        "left hand raised", "right hand raised", "both hands raised", "neither hand raised",
        "left hand is raised", "right hand is raised", "both hands are raised",
        "raise the left hand", "raise the right hand", "raise both hands",
    )
    if any(phrase in text for phrase in raised_hand_phrases) and not capabilities.has("body.raised_hands"):
        return "This request requires pose-based raised-hand recognition (body.raised_hands), which is not enabled."
    static_gesture_cues = (
        ("peace sign", "peace gesture", "v sign", "victory sign"),
        ("pointing hand", "point with your index", "index finger pointing", "pointing finger"),
        ("open palm", "open hand palm", "open hand with fingers extended"),
    )
    if any(any(cue in text for cue in group) for group in static_gesture_cues):
        if not capabilities.has("hands.static_gestures"):
            return "This request requires static hand gesture recognition (hands.static_gestures), which is not enabled."
    temporal_cues = ("stable peace sign", "stable pointing", "stable open palm", "hold a peace sign",
                     "hold the peace sign", "gesture has been held", "gesture held for",
                     "gesture changes", "gesture changed", "gesture ended", "gesture interrupted",
                     "temporal hand gesture", "hand gesture transition")
    if any(cue in text for cue in temporal_cues) and not capabilities.has("hands.temporal_gestures"):
        return "This request requires temporal hand gesture recognition (hands.temporal_gestures), which is not enabled."
    if "index finger" in text and not any(cue in text for cue in (
            "index finger pointing", "point with your index", "pointing hand")):
        return "Individual finger detection is not a supported entity capability."
    if any(cue in text for cue in ("closed fist", "fist", "pinch", "pinching")):
        return "Closed-fist and pinch gestures are not supported in this phase."
    cues = (
        (("gesture recognition", "recognize gestures", "detect gestures", "gesture classification", "hand signal",
          "hand gestures", "gestures in the frame"),
         "hands.gesture_classification", "hand gesture classification"),
        (("finger state", "fingers are closed", "palm gesture",
          "fingers are curled", "finger is pointing", "thumbs up",
          "fingers are extended", "fingers extended", "waving hand gesture"),
         "hands.gesture_classification", "hand gesture/finger-state classification"),
        (("close both eyes", "closes both eyes", "closed eyes", "eyes are closed", "eyes closed",
          "both eyes closed", "closes their eyes", "close their eyes", "eye is open", "eyes stay closed",
          "eye state", "blink", "winking", "wink"),
         "face.eye_state", "eye-state analysis"),
        (("raise both arms", "raises both arms", "arm above", "arms above", "arm position"), "body.arm_position", "arm-position analysis"),
        (("sit down", "sits down", "sitting down", "sitting posture", "body posture", "slouch",
          "crouch", "lying down", "kneel", "kneels", "standing straight", "standing or sitting",
          "bending over"), "body.posture_classification", "posture classification"),
        (("picks up", "pick up", "picked up", "pick a", "grabs", "grab the", "hand touching",
          "touching", "touches", "near the", "near an", "near a ", "next to", "beside",
          "oriented toward", "facing the", "puts a", "put a", "on a table", "on table",
          "interaction", "interact", "holding", "carrying", "pick-up"),
         "relationships.touching", "cross-entity interaction recognition"),
        (("movement recognition", "movement is", "walking", "running", "object moves"), "body.movement_classification", "movement classification"),
    )
    for phrases, required, label in cues:
        if any(phrase in text for phrase in phrases) and not capabilities.has(required):
            return f"This request requires {label} ({required}), which no enabled backend declares."
    spatial_area = any(word in text for word in ("region", "zone", "area"))
    entry_request = any(word in text for word in ("enter", "enters", "entering", "crossing", "crosses", "inside"))
    coords = re.search(r"\[([^\]]*)\]", text)
    valid_region = False
    if coords:
        try:
            values = [float(part.strip()) for part in coords.group(1).split(",")]
            valid_region = (len(values) == 4 and all(0 <= value <= 1 for value in values)
                            and values[0] < values[2] and values[1] < values[3])
        except ValueError:
            pass
    if ("region" in text or spatial_area and entry_request) and not valid_region:
        return "Please provide the region as normalized image coordinates [x_min, y_min, x_max, y_max] in the range 0 to 1."
    return None


def _object_class_values(node: ConditionDefinition) -> set[str]:
    result = {str(node.value)} if (node.kind == ConditionKind.CONDITION and node.entity_type == EntityType.OBJECT
                                   and node.attribute in {"class", "label"}) else set()
    for child in (*node.children, *node.steps):
        result.update(_object_class_values(child))
    if node.child is not None:
        result.update(_object_class_values(node.child))
    return result


def _box_feature(entity_type: EntityType) -> str:
    prefix = {
        EntityType.HAND: "hands", EntityType.FACE: "face", EntityType.BODY: "body",
        EntityType.PERSON: "body", EntityType.OBJECT: "objects", EntityType.UNKNOWN: "unknown",
    }[entity_type]
    return f"{prefix}.bounding_box"


def _generic_attribute_feature(entity_type: EntityType, attribute: str | None) -> str:
    prefix = {
        EntityType.HAND: "hands", EntityType.FACE: "face", EntityType.BODY: "body",
        EntityType.PERSON: "body", EntityType.OBJECT: "objects", EntityType.UNKNOWN: "unknown",
    }[entity_type]
    return f"{prefix}.attributes.{attribute or 'unknown'}"

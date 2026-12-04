"""Strict data contracts for local instruction compilation."""

from enum import StrEnum
from copy import deepcopy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from universal_vision.rules.schema import ConditionKind, RuleDefinition, RuleOperator
from universal_vision.scene.entities import EntityType


class CompilationDisposition(StrEnum):
    READY = "ready"
    CLARIFICATION = "clarification"
    UNSUPPORTED = "unsupported"


class PerceptionModule(StrEnum):
    HANDS = "hands"
    FACE = "face"
    BODY = "body"
    OBJECTS = "objects"
    RELATIONSHIPS = "relationships"


class InstructionResponse(BaseModel):
    """Model response is data only; Pydantic and semantic checks remain authoritative."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    disposition: CompilationDisposition
    rule: RuleDefinition | None = None
    required_entities: tuple[EntityType, ...] = Field(default=(), json_schema_extra={"uniqueItems": True})
    required_modules: tuple[PerceptionModule, ...] = Field(default=(), json_schema_extra={"uniqueItems": True})
    requested_features: tuple[str, ...] = Field(default=(), json_schema_extra={"uniqueItems": True})
    temporal_requirements: tuple[str, ...] = Field(default=(), json_schema_extra={"uniqueItems": True})
    clarification_question: str | None = None
    unsupported_reason: str | None = None

    @model_validator(mode="after")
    def validate_disposition(self) -> "InstructionResponse":
        if self.disposition == CompilationDisposition.READY:
            if self.rule is None:
                raise ValueError("ready disposition requires a rule")
            if self.clarification_question or self.unsupported_reason:
                raise ValueError("ready response cannot include a clarification or unsupported reason")
        elif self.disposition == CompilationDisposition.CLARIFICATION:
            if self.rule is not None or not self.clarification_question:
                raise ValueError("clarification disposition requires a question and no rule")
        elif self.disposition == CompilationDisposition.UNSUPPORTED:
            if self.rule is not None or not self.unsupported_reason:
                raise ValueError("unsupported disposition requires a reason and no rule")
        if len(self.required_modules) != len(set(self.required_modules)):
            raise ValueError("required_modules must not contain duplicates")
        if len(self.required_entities) != len(set(self.required_entities)):
            raise ValueError("required_entities must not contain duplicates")
        if len(self.requested_features) != len(set(self.requested_features)):
            raise ValueError("requested_features must not contain duplicates")
        if len(self.temporal_requirements) != len(set(self.temporal_requirements)):
            raise ValueError("temporal_requirements must not contain duplicates")
        return self


class InstructionDecision(BaseModel):
    """Minimal model-authored decision; redundant declarations are derived locally."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    disposition: CompilationDisposition
    rule: RuleDefinition | None = None
    clarification_question: str | None = None
    unsupported_reason: str | None = None

    @model_validator(mode="after")
    def validate_disposition(self) -> "InstructionDecision":
        if self.disposition == CompilationDisposition.READY:
            if self.rule is None or self.clarification_question or self.unsupported_reason:
                raise ValueError("ready requires a rule and cannot include a clarification or unsupported reason")
        elif self.disposition == CompilationDisposition.CLARIFICATION:
            if self.rule is not None or not self.clarification_question or self.unsupported_reason:
                raise ValueError("clarification requires one question and no rule")
        elif self.disposition == CompilationDisposition.UNSUPPORTED:
            if self.rule is not None or not self.unsupported_reason or self.clarification_question:
                raise ValueError("unsupported requires one reason and no rule")
        return self


def instruction_decision_json_schema(instruction: str = "") -> dict:
    """JSON Schema union for the only legal model-authored decision shapes."""
    base = InstructionDecision.model_json_schema()
    properties = base["properties"]
    definitions = base.get("$defs", {})
    definition = definitions.get("RuleDefinition", {})
    text = instruction.casefold()
    if not any(term in text for term in ("event named", "event called", "event name")):
        definition.get("properties", {}).pop("event_name", None)
    if "confidence" not in text:
        definition.get("properties", {}).pop("confidence_threshold", None)
    rule_ref = next(item for item in properties["rule"]["anyOf"] if item.get("$ref"))

    def branch(disposition: str, allowed: dict[str, dict], required: list[str]) -> dict:
        return {"type": "object", "properties": {
            "disposition": {"type": "string", "enum": [disposition]}, **allowed,
        }, "required": required, "additionalProperties": False}

    definitions["ConditionDefinition"] = _condition_json_schema(definitions["ConditionDefinition"], instruction)
    return {
        "$defs": definitions,
        "oneOf": [
            branch("ready", {"rule": rule_ref}, ["disposition", "rule"]),
            branch("clarification", {"clarification_question": {"type": "string", "minLength": 1}},
                   ["disposition", "clarification_question"]),
            branch("unsupported", {"unsupported_reason": {"type": "string", "minLength": 1}},
                   ["disposition", "unsupported_reason"]),
        ],
    }


def _condition_json_schema(base: dict, instruction: str) -> dict:
    """Expose the schema's node-kind/operator invariants to constrained decoding."""
    source = base["properties"]
    condition_ref = {"$ref": "#/$defs/ConditionDefinition"}

    def object_branch(kind: str, properties: dict, required: list[str]) -> dict:
        return {"type": "object", "properties": {
            "kind": {"type": "string", "enum": [kind]}, **properties,
        }, "required": ["kind", *required], "additionalProperties": False}

    def condition_branch(operator: RuleOperator, allowed: tuple[str, ...], required: tuple[str, ...]) -> dict:
        fields = {name: deepcopy(source[name]) for name in allowed if name in source}
        fields["operator"] = {"type": "string", "enum": [operator.value]}
        if "value" in allowed:
            if operator in {RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN,
                            RuleOperator.COUNT_EQUALS, RuleOperator.COUNT_GREATER_THAN,
                            RuleOperator.COUNT_LESS_THAN}:
                fields["value"] = {"type": "integer" if operator in {
                    RuleOperator.COUNT_EQUALS, RuleOperator.COUNT_GREATER_THAN,
                    RuleOperator.COUNT_LESS_THAN} else "number", "minimum": 0 if operator in {
                    RuleOperator.COUNT_EQUALS, RuleOperator.COUNT_GREATER_THAN,
                    RuleOperator.COUNT_LESS_THAN} else None}
                if fields["value"].get("minimum") is None:
                    fields["value"].pop("minimum")
            elif operator in {RuleOperator.GESTURE_IS, RuleOperator.POSE_IS,
                              RuleOperator.MOVEMENT_IS, RuleOperator.RELATIONSHIP_IS}:
                fields["value"] = {"type": "string"}
            elif operator == RuleOperator.HAND_GESTURE_STABLE or operator == RuleOperator.HAND_GESTURE_ENDED:
                fields["value"] = {"type": "string", "enum": ["PEACE_SIGN", "POINTING", "OPEN_PALM"]}
            elif operator == RuleOperator.HAND_GESTURE_CHANGED:
                gestures = ["PEACE_SIGN", "POINTING", "OPEN_PALM"]
                fields["value"] = {"type": "string", "enum": [f"{a}->{b}" for a in gestures for b in gestures if a != b]}
            elif operator == RuleOperator.HAND_GESTURE_INTERRUPTED:
                fields["value"] = {"type": "string", "enum": [
                    "ANY", "UNKNOWN_OBSERVATION", "HAND_NOT_DETECTED", "MISSING_TRACKING_ID",
                    "MISSING_STREAM_ID", "TRACKING_ID_COLLISION", "TIMESTAMP_DISCONTINUITY",
                    "DUPLICATE_TIMESTAMP", "OUT_OF_ORDER_TIMESTAMP", "STREAM_ENDED", "EXPLICIT_RESET"]}
            elif operator == RuleOperator.HAND_MOTION_IS:
                fields["value"] = {"type": "string", "enum": ["WAVING"]}
            elif operator == RuleOperator.EQUALS:
                fields["value"] = {"type": ["string", "integer", "number", "boolean"]}
        return object_branch(ConditionKind.CONDITION.value,
                             {"operator": fields.pop("operator"), **fields}, list(required) + ["operator"])

    text = instruction.casefold()
    identifier_fields = tuple(name for name, cue in (("entity_id", "entity_id"), ("tracking_id", "tracking_id"))
                              if cue in text or cue.replace("_", " ") in text)
    if "confidence" in text:
        identifier_fields += ("confidence_threshold",)
    variants = []
    for kind in (ConditionKind.ALL, ConditionKind.ANY):
        children = deepcopy(source["children"])
        children["items"] = condition_ref
        children["minItems"] = 1
        variants.append(object_branch(kind.value, {"children": children}, ["children"]))
    variants.append(object_branch(ConditionKind.NOT.value, {"child": condition_ref}, ["child"]))
    for kind in (ConditionKind.HOLD_FOR, ConditionKind.WITHIN, ConditionKind.COOLDOWN):
        variants.append(object_branch(kind.value, {"child": condition_ref,
            "duration_seconds": deepcopy(source["duration_seconds"])}, ["child", "duration_seconds"]))
    for kind in (ConditionKind.RISING_EDGE, ConditionKind.FALLING_EDGE):
        variants.append(object_branch(kind.value, {"child": condition_ref}, ["child"]))
    steps = deepcopy(source["steps"])
    steps["items"] = condition_ref
    steps["minItems"] = 2
    if text.count("then") + text.count("followed by") == 1 or (
            "first " in text and " second" in text):
        steps["maxItems"] = 2
    variants.append(object_branch(ConditionKind.SEQUENCE.value,
        {"steps": steps, "timeout_seconds": deepcopy(source["timeout_seconds"])}, ["steps", "timeout_seconds"]))

    def predicate(allowed: tuple[str, ...], required: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return ("entity_type", *allowed, *identifier_fields), ("entity_type", *required)

    for op in RuleOperator:
        if op in {RuleOperator.ENTITY_PRESENT, RuleOperator.TRACKED_ENTITY_PRESENT}:
            allowed, required = ("entity_type", *identifier_fields), ()
            if op == RuleOperator.TRACKED_ENTITY_PRESENT:
                required = ("entity_type",)
        elif op in {RuleOperator.COUNT_EQUALS, RuleOperator.COUNT_GREATER_THAN, RuleOperator.COUNT_LESS_THAN}:
            allowed, required = predicate(("value",), ("value",))
        elif op == RuleOperator.RELATIONSHIP_IS:
            allowed, required = predicate(("other_entity_type", "value"), ("other_entity_type", "value"))
        elif op == RuleOperator.RAISED_HAND_IS:
            allowed, required = predicate(("value",), ("value",))
            branch = condition_branch(op, allowed, required)
            branch["properties"]["entity_type"] = {"type": "string", "enum": [EntityType.BODY.value]}
            branch["properties"]["value"] = {"type": "string", "enum": ["LEFT", "RIGHT", "BOTH", "NONE"]}
            variants.append(branch)
            continue
        elif op == RuleOperator.HAND_MOTION_IS:
            allowed, required = predicate(("value", "attribute"), ("value",))
            branch = condition_branch(op, allowed, required)
            branch["properties"]["entity_type"] = {"type": "string", "enum": [EntityType.HAND.value]}
            branch["properties"]["value"] = {"type": "string", "enum": ["WAVING"]}
            branch["properties"]["attribute"] = {"type": "string", "enum": ["LEFT", "RIGHT"]}
            variants.append(branch)
            continue
        elif op in {RuleOperator.HAND_GESTURE_STABLE, RuleOperator.HAND_GESTURE_CHANGED,
                    RuleOperator.HAND_GESTURE_ENDED, RuleOperator.HAND_GESTURE_INTERRUPTED}:
            allowed, required = predicate(("value",), ("value",))
            branch = condition_branch(op, allowed, required)
            branch["properties"]["entity_type"] = {"type": "string", "enum": [EntityType.HAND.value]}
            variants.append(branch)
            continue
        elif op in {RuleOperator.POSITION_INSIDE, RuleOperator.POSITION_OUTSIDE}:
            allowed, required = predicate(("region",), ("region",))
            fields_region = {"type": "array", "minItems": 4, "maxItems": 4,
                             "items": {"type": "number", "minimum": 0, "maximum": 1}}
            branch = condition_branch(op, allowed, required)
            branch["properties"]["region"] = fields_region
            variants.append(branch)
            continue
        elif op in {RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE}:
            allowed, required = predicate(("other_entity_type", "minimum"), ("other_entity_type", "minimum"))
        elif op == RuleOperator.ANGLE_BETWEEN:
            allowed, required = predicate(("attribute", "minimum", "maximum"), ("attribute", "minimum", "maximum"))
        elif op in {RuleOperator.EQUALS, RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN,
                    RuleOperator.GESTURE_IS, RuleOperator.POSE_IS, RuleOperator.MOVEMENT_IS}:
            allowed, required = predicate(("attribute", "value"), ("value",))
            if op in {RuleOperator.EQUALS, RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN}:
                required = (*required, "attribute")
        else:
            continue
        variants.append(condition_branch(op, allowed, required))

    presence_type = _simple_presence_entity(instruction)
    if presence_type is not None:
        presence = next(item for item in variants
                        if item["properties"].get("operator", {}).get("enum") == [RuleOperator.ENTITY_PRESENT.value])
        presence["properties"]["entity_type"] = {"type": "string", "enum": [presence_type]}
        if "entity_type" not in presence["required"]:
            presence["required"].append("entity_type")
        variants = [presence]
    return {"oneOf": variants}


def _simple_presence_entity(instruction: str) -> str | None:
    """Narrow decoding only for an unambiguous single-entity presence request."""
    text = instruction.casefold()
    if any(term in text for term in ("left", "right", "gesture", "fist", "palm", "finger",
            "eye", "pose", "posture", "classify", "classification", "region", "zone", "area",
            "inside", "outside", "near", "touch", "then", "followed", "angle", "count",
            "greater", "less", "more than", "fewer than", "track", "tracking", "follow",
            "monitor", "persistent", "stable id", "across frames", "between frames")):
        return None
    entities = []
    if any(term in text for term in ("hand", "hands")):
        entities.append("hand")
    if any(term in text for term in ("face", "faces")):
        entities.append("face")
    if any(term in text for term in ("body", "person", "people", "pose")):
        entities.append("body")
    if "object" in text and not any(term in text for term in ("car", "bottle", "cup", "book", "chair", "vehicle")):
        entities.append("object")
    return entities[0] if len(entities) == 1 else None


class ConnectionStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    available: bool
    endpoint: str
    model_id: str | None = None
    error: str | None = None


class CompilationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    disposition: Literal["ready", "clarification", "unsupported", "error"]
    rule_id: str | None = None
    required_entities: tuple[EntityType, ...] = ()
    required_modules: tuple[PerceptionModule, ...] = ()
    requested_features: tuple[str, ...] = ()
    temporal_requirements: tuple[str, ...] = ()
    clarification_question: str | None = None
    explanation: str | None = None
    ast: object | None = None
    raw_response: str | None = None
    json_valid: bool = False
    compiled: bool = False
    json_decoding_error: str | None = None
    schema_validation_error: str | None = None
    semantic_validation_error: str | None = None
    rule_compilation_error: str | None = None
    provider_error: str | None = None
    preflight_error: str | None = None

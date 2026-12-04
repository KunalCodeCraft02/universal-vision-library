"""Strict JSON-compatible rule definition models."""

from enum import StrEnum
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from universal_vision.scene.entities import EntityType


class RuleOperator(StrEnum):
    EQUALS = "EQUALS"
    GREATER_THAN = "GREATER_THAN"
    LESS_THAN = "LESS_THAN"
    DISTANCE_BELOW = "DISTANCE_BELOW"
    DISTANCE_ABOVE = "DISTANCE_ABOVE"
    ANGLE_BETWEEN = "ANGLE_BETWEEN"
    POSITION_INSIDE = "POSITION_INSIDE"
    POSITION_OUTSIDE = "POSITION_OUTSIDE"
    GESTURE_IS = "GESTURE_IS"
    FINGER_STATE_IS = "FINGER_STATE_IS"
    RAISED_HAND_IS = "RAISED_HAND_IS"
    POSE_ACTION = "POSE_ACTION"
    HAND_GESTURE_STABLE = "HAND_GESTURE_STABLE"
    HAND_GESTURE_CHANGED = "HAND_GESTURE_CHANGED"
    HAND_GESTURE_ENDED = "HAND_GESTURE_ENDED"
    HAND_GESTURE_INTERRUPTED = "HAND_GESTURE_INTERRUPTED"
    HAND_MOTION_IS = "HAND_MOTION_IS"
    POSE_IS = "POSE_IS"
    MOVEMENT_IS = "MOVEMENT_IS"
    ENTITY_PRESENT = "ENTITY_PRESENT"
    TRACKED_ENTITY_PRESENT = "TRACKED_ENTITY_PRESENT"
    COUNT_EQUALS = "COUNT_EQUALS"
    COUNT_GREATER_THAN = "COUNT_GREATER_THAN"
    COUNT_LESS_THAN = "COUNT_LESS_THAN"
    RELATIONSHIP_IS = "RELATIONSHIP_IS"


class ConditionKind(StrEnum):
    ALL = "ALL"
    ANY = "ANY"
    NOT = "NOT"
    CONDITION = "CONDITION"
    HOLD_FOR = "HOLD_FOR"
    WITHIN = "WITHIN"
    SEQUENCE = "SEQUENCE"
    COOLDOWN = "COOLDOWN"
    RISING_EDGE = "RISING_EDGE"
    FALLING_EDGE = "FALLING_EDGE"


class ConditionDefinition(BaseModel):
    """Closed recursive rule schema. Unused fields are rejected per node kind."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ConditionKind
    children: tuple["ConditionDefinition", ...] = ()
    child: "ConditionDefinition | None" = None
    steps: tuple["ConditionDefinition", ...] = ()
    operator: RuleOperator | None = None
    entity_type: EntityType | None = None
    entity_id: str | None = None
    tracking_id: str | None = None
    attribute: str | None = None
    value: Any = None
    minimum: float | None = Field(default=None, ge=0)
    maximum: float | None = Field(default=None, ge=0)
    confidence_threshold: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    duration_seconds: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    timeout_seconds: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    region: tuple[float, float, float, float] | None = None
    other_entity_type: EntityType | None = None

    @model_validator(mode="after")
    def validate_shape(self) -> "ConditionDefinition":
        logical = self.kind in {ConditionKind.ALL, ConditionKind.ANY}
        if logical and (not self.children or self.child is not None or self.steps):
            raise ValueError(f"{self.kind} requires children only")
        if self.kind == ConditionKind.NOT and (self.child is None or self.children or self.steps):
            raise ValueError("NOT requires exactly one child")
        temporal_unary = {ConditionKind.HOLD_FOR, ConditionKind.WITHIN, ConditionKind.COOLDOWN,
                          ConditionKind.RISING_EDGE, ConditionKind.FALLING_EDGE}
        if self.kind in temporal_unary and (self.child is None or self.children or self.steps):
            raise ValueError(f"{self.kind} requires exactly one child")
        if self.kind == ConditionKind.SEQUENCE and (len(self.steps) < 2 or self.child is not None or self.children):
            raise ValueError("SEQUENCE requires at least two ordered steps")
        if self.kind == ConditionKind.CONDITION and (self.operator is None or self.children or self.child or self.steps):
            raise ValueError("CONDITION requires one operator and no nested nodes")
        if self.kind != ConditionKind.CONDITION and any(value is not None for value in (
            self.operator, self.entity_type, self.entity_id, self.tracking_id, self.attribute,
            self.value, self.minimum, self.maximum, self.region, self.other_entity_type
        )):
            raise ValueError(f"{self.kind} cannot contain predicate fields")
        if self.kind not in {ConditionKind.HOLD_FOR, ConditionKind.WITHIN, ConditionKind.COOLDOWN} and self.duration_seconds is not None:
            raise ValueError(f"{self.kind} cannot contain duration_seconds")
        if self.kind != ConditionKind.SEQUENCE and self.timeout_seconds is not None:
            raise ValueError(f"{self.kind} cannot contain timeout_seconds")
        if self.kind in {ConditionKind.HOLD_FOR, ConditionKind.WITHIN, ConditionKind.COOLDOWN} and self.duration_seconds is None:
            raise ValueError(f"{self.kind} requires duration_seconds")
        if self.kind == ConditionKind.SEQUENCE and self.timeout_seconds is None:
            raise ValueError("SEQUENCE requires timeout_seconds")
        if self.kind == ConditionKind.CONDITION:
            value_ops = {RuleOperator.EQUALS, RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN,
                         RuleOperator.GESTURE_IS, RuleOperator.POSE_IS, RuleOperator.MOVEMENT_IS,
                         RuleOperator.FINGER_STATE_IS,
                         RuleOperator.RAISED_HAND_IS,
                         RuleOperator.POSE_ACTION,
                         RuleOperator.HAND_GESTURE_STABLE, RuleOperator.HAND_GESTURE_CHANGED,
                         RuleOperator.HAND_GESTURE_ENDED, RuleOperator.HAND_GESTURE_INTERRUPTED,
                         RuleOperator.HAND_MOTION_IS,
                         RuleOperator.COUNT_EQUALS, RuleOperator.COUNT_GREATER_THAN,
                         RuleOperator.COUNT_LESS_THAN, RuleOperator.RELATIONSHIP_IS}
            if self.operator in value_ops and "value" not in self.model_fields_set:
                raise ValueError(f"{self.operator} requires value")
            if self.operator not in value_ops and "value" in self.model_fields_set:
                raise ValueError(f"{self.operator} does not accept value")
            if self.operator != RuleOperator.ENTITY_PRESENT and self.entity_type is None:
                raise ValueError(f"{self.operator} requires entity_type")
            count_ops = {RuleOperator.COUNT_EQUALS, RuleOperator.COUNT_GREATER_THAN, RuleOperator.COUNT_LESS_THAN}
            if self.operator in count_ops and (isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0):
                raise ValueError("Count conditions require a non-negative integer value")
            if self.operator == RuleOperator.RELATIONSHIP_IS and self.other_entity_type is None:
                raise ValueError("RELATIONSHIP_IS requires other_entity_type")
            if self.operator == RuleOperator.FINGER_STATE_IS:
                if self.entity_type != EntityType.HAND:
                    raise ValueError("FINGER_STATE_IS requires entity_type=hand")
                if not isinstance(self.attribute, str) or self.attribute not in {"thumb", "index", "middle", "ring", "pinky"}:
                    raise ValueError("FINGER_STATE_IS attribute must name a supported finger")
                if not isinstance(self.value, str) or self.value not in {"EXTENDED", "FOLDED"}:
                    raise ValueError("FINGER_STATE_IS value must be EXTENDED or FOLDED")
            if self.operator == RuleOperator.GESTURE_IS and self.entity_type == EntityType.HAND:
                if self.value not in {"PEACE_SIGN", "POINTING", "OPEN_PALM"}:
                    raise ValueError("Hand GESTURE_IS supports only PEACE_SIGN, POINTING, or OPEN_PALM")
            if self.operator == RuleOperator.RAISED_HAND_IS:
                if self.entity_type != EntityType.BODY:
                    raise ValueError("RAISED_HAND_IS requires entity_type=body")
                if not isinstance(self.value, str) or self.value not in {"LEFT", "RIGHT", "BOTH", "NONE"}:
                    raise ValueError("RAISED_HAND_IS value must be LEFT, RIGHT, BOTH, or NONE")
            if self.operator == RuleOperator.POSE_ACTION:
                if self.entity_type != EntityType.BODY or self.value not in {"RAISING_HAND", "LOWERING_HAND"}:
                    raise ValueError("POSE_ACTION requires entity_type=body and RAISING_HAND or LOWERING_HAND")
                if self.attribute not in {None, "LEFT", "RIGHT"}:
                    raise ValueError("POSE_ACTION attribute must be LEFT, RIGHT, or omitted")
            if self.operator in {RuleOperator.HAND_GESTURE_STABLE, RuleOperator.HAND_GESTURE_CHANGED,
                                 RuleOperator.HAND_GESTURE_ENDED, RuleOperator.HAND_GESTURE_INTERRUPTED}:
                if self.entity_type != EntityType.HAND or self.attribute is not None:
                    raise ValueError(f"{self.operator} requires entity_type=hand and no attribute")
                if not isinstance(self.value, str):
                    raise ValueError(f"{self.operator} requires a string value")
                if self.operator in {RuleOperator.HAND_GESTURE_STABLE, RuleOperator.HAND_GESTURE_ENDED} and self.value not in {
                    "PEACE_SIGN", "POINTING", "OPEN_PALM"
                }:
                    raise ValueError(f"{self.operator} supports only PEACE_SIGN, POINTING, OPEN_PALM")
                if self.operator == RuleOperator.HAND_GESTURE_CHANGED:
                    parts = self.value.split("->")
                    if (len(parts) != 2 or parts[0] == parts[1]
                            or any(part not in {"PEACE_SIGN", "POINTING", "OPEN_PALM"} for part in parts)):
                        raise ValueError("HAND_GESTURE_CHANGED value must be SUPPORTED_GESTURE->SUPPORTED_GESTURE")
                if self.operator == RuleOperator.HAND_GESTURE_INTERRUPTED and self.value not in {
                    "ANY",
                    "UNKNOWN_OBSERVATION", "HAND_NOT_DETECTED", "MISSING_TRACKING_ID",
                    "MISSING_STREAM_ID", "TRACKING_ID_COLLISION", "TIMESTAMP_DISCONTINUITY",
                    "DUPLICATE_TIMESTAMP", "OUT_OF_ORDER_TIMESTAMP", "STREAM_ENDED", "EXPLICIT_RESET",
                }:
                    raise ValueError("HAND_GESTURE_INTERRUPTED value is not a supported reason code")
            if self.operator == RuleOperator.HAND_MOTION_IS:
                if self.entity_type != EntityType.HAND or self.value != "WAVING":
                    raise ValueError("HAND_MOTION_IS requires entity_type=hand and value=WAVING")
                if self.attribute not in {None, "LEFT", "RIGHT"}:
                    raise ValueError("HAND_MOTION_IS attribute must be LEFT, RIGHT, or omitted")
            if self.operator in {RuleOperator.EQUALS, RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN,
                                RuleOperator.GESTURE_IS, RuleOperator.POSE_IS, RuleOperator.MOVEMENT_IS} and not self.attribute and self.operator not in {
                RuleOperator.GESTURE_IS, RuleOperator.POSE_IS, RuleOperator.MOVEMENT_IS
            }:
                raise ValueError(f"{self.operator} requires attribute")
            if self.operator in {RuleOperator.POSITION_INSIDE, RuleOperator.POSITION_OUTSIDE} and self.region is None:
                raise ValueError("Position conditions require region [x_min, y_min, x_max, y_max]")
            if self.operator == RuleOperator.ANGLE_BETWEEN and (self.minimum is None or self.maximum is None or self.minimum > self.maximum):
                raise ValueError("ANGLE_BETWEEN requires ordered minimum and maximum degrees")
            if self.operator in {RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE} and self.other_entity_type is None:
                raise ValueError("Distance conditions require other_entity_type")
            if self.operator in {RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE} and self.minimum is None:
                raise ValueError("Distance conditions require minimum as a normalized distance threshold")
            if self.operator == RuleOperator.DISTANCE_BELOW and self.maximum is not None:
                raise ValueError("DISTANCE_BELOW does not accept maximum")
            if self.operator == RuleOperator.DISTANCE_ABOVE and self.maximum is not None:
                raise ValueError("DISTANCE_ABOVE does not accept maximum")
            if self.operator == RuleOperator.ANGLE_BETWEEN and not self.attribute:
                raise ValueError("ANGLE_BETWEEN requires an angle attribute in degrees")
            if self.operator in {RuleOperator.ENTITY_PRESENT, RuleOperator.TRACKED_ENTITY_PRESENT, *count_ops, RuleOperator.RELATIONSHIP_IS,
                                 RuleOperator.RAISED_HAND_IS,
                                 RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE,
                                 RuleOperator.POSITION_INSIDE, RuleOperator.POSITION_OUTSIDE} and self.attribute is not None:
                raise ValueError(f"{self.operator} does not accept an attribute")
            if self.operator not in {RuleOperator.ANGLE_BETWEEN} and (self.minimum is not None or self.maximum is not None) and self.operator not in {
                RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE
            }:
                raise ValueError(f"{self.operator} does not accept numeric range fields")
            if self.operator not in {RuleOperator.POSITION_INSIDE, RuleOperator.POSITION_OUTSIDE} and self.region is not None:
                raise ValueError(f"{self.operator} does not accept region")
            if self.operator not in {RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE,
                                     RuleOperator.RELATIONSHIP_IS} and self.other_entity_type is not None:
                raise ValueError(f"{self.operator} does not accept other_entity_type")
            if self.operator in {RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN}:
                if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                    raise ValueError(f"{self.operator} requires a numeric value")
                if not math.isfinite(float(self.value)):
                    raise ValueError(f"{self.operator} value must be finite")
            if self.operator == RuleOperator.EQUALS and (
                self.value is None or isinstance(self.value, (dict, list, tuple, set))
            ):
                raise ValueError("EQUALS requires a non-null scalar value")
            if self.operator in {RuleOperator.GESTURE_IS, RuleOperator.POSE_IS,
                                 RuleOperator.MOVEMENT_IS, RuleOperator.RELATIONSHIP_IS,
                                 RuleOperator.FINGER_STATE_IS, RuleOperator.RAISED_HAND_IS} and not isinstance(self.value, str):
                raise ValueError(f"{self.operator} requires a string value")
            if self.operator in {RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE}:
                if self.minimum is not None and not math.isfinite(self.minimum):
                    raise ValueError("Distance threshold must be finite")
            if self.operator == RuleOperator.ANGLE_BETWEEN and self.minimum is not None and self.maximum is not None:
                if not math.isfinite(self.minimum) or not math.isfinite(self.maximum):
                    raise ValueError("Angle bounds must be finite")
        if self.region is not None:
            if len(self.region) != 4 or not all(0 <= coordinate <= 1 for coordinate in self.region):
                raise ValueError("Region coordinates must be four normalized values in [0, 1]")
            if self.region[0] >= self.region[2] or self.region[1] >= self.region[3]:
                raise ValueError("Region minimums must be less than maximums")
        return self


ConditionDefinition.model_rebuild()


class RuleDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(min_length=1)
    condition: ConditionDefinition
    subject_type: EntityType | None = None
    confidence_threshold: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    event_name: str | None = None

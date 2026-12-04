"""Semantic validation helpers for supported rule contracts."""

from universal_vision.core.exceptions import UnsupportedInstructionError
from universal_vision.rules.schema import ConditionDefinition, ConditionKind, RuleDefinition, RuleOperator
from universal_vision.scene.entities import EntityType
from universal_vision.scene.relationships import RelationshipType


def validate_rule(definition: RuleDefinition) -> RuleDefinition:
    """Validate semantic support recursively after structural Pydantic validation."""
    def visit(node: ConditionDefinition, path: str) -> None:
        if node.kind == ConditionKind.CONDITION:
            if node.operator in {RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN,
                                 RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE}:
                value = node.value if node.operator in {RuleOperator.GREATER_THAN, RuleOperator.LESS_THAN} else node.minimum
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise UnsupportedInstructionError(f"{path}: {node.operator} requires a numeric threshold")
            if node.operator in {RuleOperator.GESTURE_IS, RuleOperator.POSE_IS, RuleOperator.MOVEMENT_IS} and not isinstance(node.value, str):
                raise UnsupportedInstructionError(f"{path}: {node.operator} requires a string value")
            if node.operator == RuleOperator.FINGER_STATE_IS and node.value not in {"EXTENDED", "FOLDED"}:
                raise UnsupportedInstructionError(f"{path}: FINGER_STATE_IS accepts only EXTENDED or FOLDED")
            if node.operator == RuleOperator.GESTURE_IS and node.entity_type == EntityType.HAND:
                if node.value not in {"PEACE_SIGN", "POINTING", "OPEN_PALM"}:
                    raise UnsupportedInstructionError(
                        f"{path}: hand GESTURE_IS accepts only PEACE_SIGN, POINTING, or OPEN_PALM")
            if node.operator == RuleOperator.RAISED_HAND_IS:
                if node.entity_type != EntityType.BODY or node.value not in {"LEFT", "RIGHT", "BOTH", "NONE"}:
                    raise UnsupportedInstructionError(
                        f"{path}: RAISED_HAND_IS requires a body and LEFT, RIGHT, BOTH, or NONE")
            if node.operator in {RuleOperator.HAND_GESTURE_STABLE, RuleOperator.HAND_GESTURE_CHANGED,
                                 RuleOperator.HAND_GESTURE_ENDED, RuleOperator.HAND_GESTURE_INTERRUPTED}:
                # The closed value contract is enforced by ConditionDefinition.
                if node.entity_type != EntityType.HAND:
                    raise UnsupportedInstructionError(f"{path}: temporal hand gesture conditions require a hand")
            if node.operator == RuleOperator.HAND_MOTION_IS and node.entity_type != EntityType.HAND:
                raise UnsupportedInstructionError(f"{path}: HAND_MOTION_IS requires a hand")
            if node.operator == RuleOperator.RELATIONSHIP_IS and not isinstance(node.value, str):
                raise UnsupportedInstructionError(f"{path}: RELATIONSHIP_IS requires a relationship type string")
            if node.operator == RuleOperator.RELATIONSHIP_IS and node.value not in {item.value for item in RelationshipType}:
                raise UnsupportedInstructionError(f"{path}: unsupported relationship type {node.value!r}")
        for index, child in enumerate(node.children):
            visit(child, f"{path}/children[{index}]")
        if node.child is not None:
            visit(node.child, f"{path}/child")
        for index, child in enumerate(node.steps):
            visit(child, f"{path}/steps[{index}]")

    visit(definition.condition, "condition")
    return definition

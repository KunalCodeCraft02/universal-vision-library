"""Compile strictly validated JSON rule definitions into the typed AST."""

from universal_vision.rules.ast import (AllNode, AnyNode, ConditionNode, CooldownNode, FallingEdgeNode,
                                        HoldForNode, NotNode, PredicateNode, RisingEdgeNode, RuleAST,
                                        SequenceNode, WithinNode)
from universal_vision.rules.schema import ConditionDefinition, ConditionKind, RuleDefinition
from universal_vision.rules.validator import validate_rule


def _compile_condition(definition: ConditionDefinition, path: str) -> ConditionNode:
    kind = definition.kind
    if kind == ConditionKind.ALL:
        return AllNode(path, tuple(_compile_condition(child, f"{path}/all[{i}]") for i, child in enumerate(definition.children)))
    if kind == ConditionKind.ANY:
        return AnyNode(path, tuple(_compile_condition(child, f"{path}/any[{i}]") for i, child in enumerate(definition.children)))
    if kind == ConditionKind.NOT:
        return NotNode(path, _compile_condition(definition.child, f"{path}/not"))
    if kind == ConditionKind.CONDITION:
        return PredicateNode(path, definition.operator, definition.entity_type, definition.entity_id,
                             definition.tracking_id, definition.attribute, definition.value,
                             definition.minimum, definition.maximum, definition.confidence_threshold,
                             definition.region, definition.other_entity_type)
    if kind == ConditionKind.HOLD_FOR:
        return HoldForNode(path, _compile_condition(definition.child, f"{path}/hold"), definition.duration_seconds)
    if kind == ConditionKind.WITHIN:
        return WithinNode(path, _compile_condition(definition.child, f"{path}/within"), definition.duration_seconds)
    if kind == ConditionKind.COOLDOWN:
        return CooldownNode(path, _compile_condition(definition.child, f"{path}/cooldown"), definition.duration_seconds)
    if kind == ConditionKind.RISING_EDGE:
        return RisingEdgeNode(path, _compile_condition(definition.child, f"{path}/rising"))
    if kind == ConditionKind.FALLING_EDGE:
        return FallingEdgeNode(path, _compile_condition(definition.child, f"{path}/falling"))
    if kind == ConditionKind.SEQUENCE:
        return SequenceNode(path, tuple(_compile_condition(step, f"{path}/step[{i}]") for i, step in enumerate(definition.steps)),
                            definition.timeout_seconds)
    raise ValueError(f"Unsupported condition kind: {kind}")


def compile_rule(definition: RuleDefinition | dict) -> RuleAST:
    """Validate (when needed) and compile a declarative definition. No code execution."""
    validated = definition if isinstance(definition, RuleDefinition) else RuleDefinition.model_validate(definition)
    validated = validate_rule(validated)
    return RuleAST(validated.rule_id, _compile_condition(validated.condition, "root"),
                   validated.subject_type, validated.confidence_threshold,
                   validated.event_name or validated.rule_id)

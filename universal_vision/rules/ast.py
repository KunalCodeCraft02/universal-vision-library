"""Typed, immutable execution AST produced from validated definitions."""

from dataclasses import dataclass
from typing import Any, TypeAlias

from universal_vision.rules.schema import RuleOperator
from universal_vision.scene.entities import EntityType


@dataclass(frozen=True)
class AllNode:
    node_id: str
    children: tuple["ConditionNode", ...]


@dataclass(frozen=True)
class AnyNode:
    node_id: str
    children: tuple["ConditionNode", ...]


@dataclass(frozen=True)
class NotNode:
    node_id: str
    child: "ConditionNode"


@dataclass(frozen=True)
class PredicateNode:
    node_id: str
    operator: RuleOperator
    entity_type: EntityType | None
    entity_id: str | None
    tracking_id: str | None
    attribute: str | None
    value: Any
    minimum: float | None
    maximum: float | None
    confidence_threshold: float
    region: tuple[float, float, float, float] | None
    other_entity_type: EntityType | None


@dataclass(frozen=True)
class HoldForNode:
    node_id: str
    child: "ConditionNode"
    duration_seconds: float


@dataclass(frozen=True)
class WithinNode:
    node_id: str
    child: "ConditionNode"
    duration_seconds: float


@dataclass(frozen=True)
class CooldownNode:
    node_id: str
    child: "ConditionNode"
    duration_seconds: float


@dataclass(frozen=True)
class RisingEdgeNode:
    node_id: str
    child: "ConditionNode"


@dataclass(frozen=True)
class FallingEdgeNode:
    node_id: str
    child: "ConditionNode"


@dataclass(frozen=True)
class SequenceNode:
    node_id: str
    steps: tuple["ConditionNode", ...]
    timeout_seconds: float


ConditionNode: TypeAlias = (AllNode | AnyNode | NotNode | PredicateNode | HoldForNode | WithinNode |
                            CooldownNode | RisingEdgeNode | FallingEdgeNode | SequenceNode)


@dataclass(frozen=True)
class RuleAST:
    rule_id: str
    condition: ConditionNode
    subject_type: EntityType | None
    confidence_threshold: float
    event_name: str

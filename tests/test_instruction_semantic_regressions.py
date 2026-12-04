"""Paraphrase-oriented regression set for lossy instruction interpretation."""

import json
from pathlib import Path

import pytest

from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.mock import MockLLMProvider
from universal_vision.ai.parser import InstructionParser
from universal_vision.rules.ast import AllNode, AnyNode, PredicateNode, SequenceNode
from universal_vision.rules.schema import RuleOperator

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    json.loads(line)
    for line in (ROOT / "data" / "instruction_semantic_regressions.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]


def _entity_response(entity: str) -> str:
    return json.dumps({"disposition": "ready", "rule": {"rule_id": "semantic_regression",
        "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": entity}}})


def _walk(node):
    yield node
    for child in getattr(node, "children", ()):
        yield from _walk(child)
    for step in getattr(node, "steps", ()):
        yield from _walk(step)
    child = getattr(node, "child", None)
    if child is not None:
        yield from _walk(child)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_instruction_semantic_regression_set(case):
    kind = case["kind"]
    if kind == "clarification" or kind == "unsupported":
        provider = MockLLMProvider([])
    elif kind in {"sequence", "sequence_class"}:
        reverse_steps = list(reversed(case["expected_sequence"]))
        response = {"disposition": "ready", "rule": {"rule_id": "semantic_regression",
            "condition": {"kind": "SEQUENCE", "timeout_seconds": 5, "steps": [
                ({"kind": "CONDITION", "operator": "EQUALS", "entity_type": "object",
                  "attribute": "class", "value": "car"}
                 if kind == "sequence_class" and entity == "object" else
                 {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": entity})
                for entity in reverse_steps
            ]}}}
        provider = MockLLMProvider([json.dumps(response)])
    elif kind == "unsupported_sequence_loss":
        response = {"disposition": "ready", "rule": {"rule_id": "semantic_regression",
            "condition": {"kind": "SEQUENCE", "timeout_seconds": 5, "steps": [
                {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "face"},
                {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
            ]}}}
        provider = MockLLMProvider([json.dumps(response)])
    else:
        provider = MockLLMProvider([_entity_response(case["model_entity"])])

    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse(case["instruction"])

    if kind == "clarification":
        assert result.disposition == "clarification"
        assert result.clarification_question or result.preflight_error
        assert not result.compiled and not provider.requests
        return
    if kind == "unsupported":
        assert result.disposition == "unsupported"
        assert result.explanation or result.preflight_error
        assert not result.compiled and not provider.requests
        return
    if kind == "unsupported_sequence_loss":
        assert result.disposition == "unsupported"
        assert "every named entity" in result.explanation
        assert not result.compiled and len(provider.requests) == 1
        return

    assert result.disposition == "ready" and result.compiled
    nodes = list(_walk(result.ast.condition))

    if kind in {"sequence", "sequence_class"}:
        assert isinstance(result.ast.condition, SequenceNode)
        assert [step.entity_type.value for step in result.ast.condition.steps] == case["expected_sequence"]
        if kind == "sequence_class":
            assert [step.value if step.attribute == "class" else None
                    for step in result.ast.condition.steps] == case["expected_step_classes"]
        assert "SEQUENCE" in result.temporal_requirements
        expected_modules = set(case.get("expected_modules", ["face", "hands"]))
        assert {module.value for module in result.required_modules} == expected_modules
        return

    if kind == "tracking":
        tracked = [node.entity_type.value for node in nodes
                   if isinstance(node, PredicateNode) and node.operator == RuleOperator.TRACKED_ENTITY_PRESENT]
        assert tracked == case["expected_tracked"]
        tracking_features = {
            "hand": "hands.tracking", "face": "face.tracking",
            "body": "body.tracking", "object": "objects.tracking",
        }
        entity_modules = {"hand": "hands", "face": "face", "body": "body", "object": "objects"}
        for entity in set(case["expected_tracked"]):
            assert tracking_features[entity] in result.requested_features
        assert {module.value for module in result.required_modules} == {
            entity_modules[entity] for entity in case["expected_tracked"]
        }
        for side in case.get("expected_handedness", []):
            assert any(isinstance(node, PredicateNode) and node.operator == RuleOperator.EQUALS
                       and node.attribute == "handedness" and node.value == side for node in nodes)
        return

    if kind == "object_classes":
        classes = {node.value for node in nodes if isinstance(node, PredicateNode)
                   and node.operator == RuleOperator.EQUALS and node.attribute == "class"}
        assert classes == set(case["expected_classes"])
        assert "objects.classification" in result.requested_features
        class_parent_types = {type(node).__name__ for node in nodes
                              if isinstance(node, (AllNode, AnyNode))
                              and any(isinstance(child, PredicateNode) and child.attribute == "class"
                                      for child in node.children)}
        expected_parent = "AllNode" if case["expected_combiner"] == "ALL" else "AnyNode"
        assert expected_parent in class_parent_types
        return

    if kind == "multi_entity":
        entities = {node.entity_type.value for node in nodes if isinstance(node, PredicateNode)
                    and node.entity_type is not None}
        assert entities == set(case["expected_entities"])
        assert {module.value for module in result.required_modules} == set(case["expected_modules"])
        return

    pytest.fail(f"Unknown semantic regression kind: {kind}")

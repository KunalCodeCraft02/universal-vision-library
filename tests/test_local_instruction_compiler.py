import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.mock import MockLLMProvider
from universal_vision.ai.models import InstructionResponse, instruction_decision_json_schema
from universal_vision.ai.parser import InstructionParser
from universal_vision.ai.provider import LocalLLMProvider, LocalModelConfig
from universal_vision.rules.schema import ConditionKind, RuleOperator
from universal_vision.rules.ast import AllNode, AnyNode, PredicateNode, SequenceNode


def _ready_hand_response():
    return {
        "disposition": "ready",
        "rule": {"rule_id": "hands_visible", "condition": {
            "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"
        }},
        "required_entities": ["hand"], "required_modules": ["hands"],
        "requested_features": ["hands.entities"], "temporal_requirements": [],
    }


def _ready_region_response():
    return {
        "disposition": "ready",
        "rule": {"rule_id": "car_enters", "condition": {
            "kind": "RISING_EDGE", "child": {"kind": "CONDITION", "operator": "POSITION_INSIDE",
                "entity_type": "object", "region": [0.1, 0.2, 0.8, 0.9]}
        }},
        "required_entities": ["object"], "required_modules": ["objects"],
        "requested_features": ["objects.entities", "objects.bounding_box"],
        "temporal_requirements": ["RISING_EDGE"],
    }


def _decision_response(entity_type="hand"):
    return {
        "disposition": "ready",
        "rule": {"rule_id": "entity_present", "condition": {
            "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": entity_type
        }},
    }


def test_compiles_valid_response_to_typed_ast():
    provider = MockLLMProvider([json.dumps(_ready_hand_response())])
    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse("Detect visible hands")
    assert result.disposition == "ready"
    assert result.compiled and result.json_valid
    assert result.ast.rule_id == "hands_visible"


def test_minimal_model_response_derives_output_declarations_from_intent():
    provider = MockLLMProvider([json.dumps(_decision_response("body"))])
    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse("Detect body landmarks")
    assert result.disposition == "ready"
    assert set(result.requested_features) == {"body.entities", "body.landmarks"}
    assert [module.value for module in result.required_modules] == ["body"]
    schema = provider.requests[0]["response_schema"]
    assert len(schema["oneOf"]) == 3
    assert "properties" not in schema


def test_minimal_model_response_preserves_hand_tracking_requirement():
    provider = MockLLMProvider([json.dumps(_decision_response("hand"))])
    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse(
        "Track both hands across frames")
    assert result.disposition == "ready"
    assert set(result.requested_features) == {"hands.entities", "hands.tracking"}


@pytest.mark.parametrize(("instruction", "first", "second"), [
    ("Detect a face and then a hand", "face", "hand"),
    ("First spot a hand; afterward look for a face", "hand", "face"),
])
def test_sequence_order_matches_instruction(instruction, first, second):
    # Deliberately return the reversed sequence to verify semantic enforcement.
    response = {"disposition": "ready", "rule": {"rule_id": "sequence", "condition": {
        "kind": "SEQUENCE", "timeout_seconds": 5, "steps": [
            {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": second},
            {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": first},
        ]}}}
    result = InstructionParser(MockLLMProvider([json.dumps(response)]),
                               CapabilityRegistry.builtin_mediapipe()).parse(instruction)
    assert result.disposition == "ready" and result.compiled
    assert isinstance(result.ast.condition, SequenceNode)
    assert [step.entity_type.value for step in result.ast.condition.steps] == [first, second]


@pytest.mark.parametrize("instruction", [
    "Track each hand continuously over successive frames",
    "Keep a persistent identity for every visible hand",
])
def test_tracking_intent_requires_tracked_entity_operator(instruction):
    result = InstructionParser(MockLLMProvider([json.dumps(_decision_response("hand"))]),
                               CapabilityRegistry.builtin_mediapipe()).parse(instruction)
    assert result.disposition == "ready" and result.compiled
    assert isinstance(result.ast.condition, PredicateNode)
    assert result.ast.condition.operator == RuleOperator.TRACKED_ENTITY_PRESENT
    assert "hands.tracking" in result.requested_features


def test_tracking_left_and_right_hands_independently():
    result = InstructionParser(MockLLMProvider([json.dumps(_decision_response("hand"))]),
                               CapabilityRegistry.builtin_mediapipe()).parse(
                                   "Track the left and right hands separately across frames")
    assert result.disposition == "ready" and result.compiled
    assert isinstance(result.ast.condition, AllNode)
    assert result.ast.subject_type is None
    assert len(result.ast.condition.children) == 2
    assert all(isinstance(child, AllNode) for child in result.ast.condition.children)
    assert "hands.handedness" in result.requested_features
    assert "hands.tracking" in result.requested_features


def test_ids_abbreviation_preserves_tracking_intent():
    result = InstructionParser(MockLLMProvider([json.dumps(_decision_response("hand"))]),
                               CapabilityRegistry.builtin_mediapipe()).parse(
                                   "Maintain IDs for detected hands")
    assert result.disposition == "ready" and result.compiled
    assert result.ast.condition.operator == RuleOperator.TRACKED_ENTITY_PRESENT
    assert "hands.tracking" in result.requested_features


@pytest.mark.parametrize(("instruction", "labels"), [
    ("Find a car", {"car"}),
    ("Identify both bicycles and bottles", {"bicycle", "bottle"}),
])
def test_specific_object_classes_are_explicit(instruction, labels):
    result = InstructionParser(MockLLMProvider([json.dumps(_decision_response("object"))]),
                               CapabilityRegistry.builtin_mediapipe()).parse(instruction)
    assert result.disposition == "ready" and result.compiled
    assert result.requested_features.count("objects.classification") == 1
    def values(node):
        found = {node.value} if isinstance(node, PredicateNode) and node.attribute == "class" and node.value else set()
        for child in getattr(node, "children", ()) + getattr(node, "steps", ()):
            found |= values(child)
        if getattr(node, "child", None):
            found |= values(node.child)
        return found
    assert values(result.ast.condition) == labels


def test_multi_entity_instruction_keeps_every_entity():
    result = InstructionParser(MockLLMProvider([json.dumps(_decision_response("face"))]),
                               CapabilityRegistry.builtin_mediapipe()).parse(
                                   "Detect a face and a hand in the same scene")
    assert result.disposition == "ready" and result.compiled
    assert isinstance(result.ast.condition, AllNode)
    assert {child.entity_type.value for child in result.ast.condition.children} == {"face", "hand"}
    assert set(result.required_modules[i].value for i in range(len(result.required_modules))) == {"face", "hands"}


def test_simple_presence_schema_only_allows_the_requested_entity():
    schema = instruction_decision_json_schema("Detect visible faces")
    variants = schema["$defs"]["ConditionDefinition"]["oneOf"]
    assert len(variants) == 1
    assert variants[0]["properties"]["operator"]["enum"] == ["ENTITY_PRESENT"]
    assert variants[0]["properties"]["entity_type"]["enum"] == ["face"]


def test_model_authored_clarification_does_not_validate_absent_rule_features():
    response = {"disposition": "clarification", "clarification_question": "Which region?"}
    result = InstructionParser(MockLLMProvider([json.dumps(response)]),
                               CapabilityRegistry.builtin_mediapipe()).parse("Could you detect a face?")
    assert result.disposition == "clarification"


def test_compiles_region_entry_response():
    result = InstructionParser(MockLLMProvider([json.dumps(_ready_region_response())]),
                               CapabilityRegistry.builtin_mediapipe()).parse(
                                   "Detect when a car enters region [0.1, 0.2, 0.8, 0.9]")
    assert result.disposition == "ready"
    assert result.compiled


def test_clarification_is_returned_without_compiling():
    response = {"disposition": "clarification", "clarification_question": "Which region should I monitor?"}
    result = InstructionParser(MockLLMProvider([json.dumps(response)]),
                               CapabilityRegistry.builtin_mediapipe()).parse("Detect a car entering a region")
    assert result.disposition == "clarification"
    assert not result.compiled


def test_unsupported_capability_is_rejected_before_provider_call():
    provider = MockLLMProvider([])
    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse("Detect a closed fist")
    assert result.disposition == "unsupported"
    assert "gesture" in result.explanation
    assert not provider.requests


@pytest.mark.parametrize("instruction", [
    "Detect an open palm gesture", "Recognize a peace sign", "Check whether the fingers are curled",
    "Tell whether fingers are extended",
    "Tell whether the person closes their eyes", "Check if the left eye is open",
    "Recognize a slouching posture", "Tell whether the person is crouching",
    "Detect a person lying down", "Tell when a hand touches a cup",
    "Alert when a person is near a car", "Detect a face oriented toward an object",
])
def test_known_unavailable_semantics_are_rejected_before_provider_call(instruction):
    provider = MockLLMProvider([])
    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse(instruction)
    assert result.disposition == "unsupported"
    assert result.preflight_error
    assert not provider.requests


@pytest.mark.parametrize("instruction", [
    "Alert when a bottle enters the monitored zone",
    "Detect a vehicle crossing into the area",
])
def test_zone_entry_without_coordinates_requests_clarification(instruction):
    provider = MockLLMProvider([])
    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse(instruction)
    assert result.disposition == "clarification"
    assert result.preflight_error
    assert not provider.requests


@pytest.mark.parametrize("instruction", [
    "Alert when a bottle enters the monitored zone",
    "Detect a car inside region [0.2, 0.3, 1.4, 0.9]",
    "Detect a car inside region [0.7, 0.2, 0.3, 0.9]",
])
def test_missing_or_invalid_region_requests_clarification(instruction):
    provider = MockLLMProvider([])
    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse(instruction)
    assert result.disposition == "clarification"
    assert not provider.requests


@pytest.mark.parametrize("instruction", [
    "Recognize hand gestures in the frame",
    "Determine whether a person is interacting with a chair",
])
def test_explicitly_unsupported_gesture_and_interaction_remain_unsupported(instruction):
    provider = MockLLMProvider([])
    result = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe()).parse(instruction)
    assert result.disposition == "unsupported"
    assert not provider.requests


def test_invalid_json_is_not_recovered_from_markdown():
    result = InstructionParser(MockLLMProvider(["```json\n{}\n```"]),
                               CapabilityRegistry.builtin_mediapipe()).parse("Find hands")
    assert result.disposition == "error"
    assert not result.json_valid


def test_json_schema_errors_are_reported():
    result = InstructionParser(MockLLMProvider(['{"disposition":"ready","unexpected":true}']),
                               CapabilityRegistry.builtin_mediapipe()).parse("Find hands")
    assert result.disposition == "error"
    assert result.json_valid
    assert "schema validation" in result.explanation


def test_ast_feature_mismatch_is_not_silently_accepted():
    response = _ready_hand_response()
    response["requested_features"].append("hands.tracking")
    result = InstructionParser(MockLLMProvider([json.dumps(response)]),
                               CapabilityRegistry.builtin_mediapipe()).parse("Find hands")
    assert result.disposition == "unsupported"
    assert "AST" in result.explanation


def test_invalid_response_disposition_contract_is_rejected():
    with pytest.raises(ValidationError):
        InstructionResponse.model_validate({"disposition": "ready"})


def test_provider_rejects_non_loopback_and_credentials():
    with pytest.raises(ValueError):
        LocalLLMProvider(LocalModelConfig(endpoint="https://example.com/v1"))
    with pytest.raises(ValueError):
        LocalLLMProvider(LocalModelConfig(endpoint="http://user:pass@127.0.0.1:8080/v1"))


def test_default_provider_config_is_local_and_has_no_key():
    config = LocalModelConfig()
    assert config.endpoint == "http://127.0.0.1:8080/v1"
    assert config.model_path == Path("models/SmolLM2-135M-Instruct-Q3_K_M.gguf")
    provider = LocalLLMProvider(config)
    assert provider._opener.handlers


def test_provider_checks_local_model_and_requests_constrained_json(tmp_path):
    model = tmp_path / "test.gguf"
    model.write_bytes(b"test fixture only")

    class FakeHTTPProvider(LocalLLMProvider):
        def __init__(self):
            super().__init__(LocalModelConfig(model_path=model))
            self.calls = []

        def _request(self, method, url, payload, timeout):
            self.calls.append((method, url, payload))
            if method == "GET":
                return {"data": [{"id": "local-test"}]}
            return {"choices": [{"message": {"content": "{}"}}]}

    provider = FakeHTTPProvider()
    assert provider.check_connection().available
    assert provider.generate_json(system_prompt="sys", user_prompt="user", response_schema={"type": "object"}) == "{}"
    method, url, payload = provider.calls[-1]
    assert method == "POST" and url.endswith("/chat/completions")
    assert payload["response_format"] == {"type": "json_schema", "schema": {"type": "object"}}
    assert payload["max_tokens"] == 192
    assert payload["temperature"] == 0.0
    assert payload["top_p"] == 1.0
    assert "api_key" not in payload and "Authorization" not in payload


def test_dataset_has_100_instructions_across_required_families():
    path = Path(__file__).resolve().parents[1] / "data" / "instruction_eval.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 100
    assert {"hands", "face", "body", "objects", "relationships_temporal", "temporal_sequences"} <= {
        row["category"] for row in rows
    }

from __future__ import annotations

import pytest
from pydantic import ValidationError

from universal_vision.rules.compiler import compile_rule
from universal_vision.rules.evaluator import ConditionRegistry, RuleEvaluator
from universal_vision.rules.schema import RuleDefinition
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import BoundingBox, Observation
from universal_vision.scene.relationships import Relationship, RelationshipType
from universal_vision.scene.scene_state import SceneState


def pred(attribute: str, value: object, entity_type: str = "person", operator: str = "EQUALS") -> dict:
    return {"kind": "CONDITION", "operator": operator, "entity_type": entity_type,
            "attribute": attribute, "value": value}


def scene(timestamp: float, values: dict[str, dict], *, tracking: dict[str, str] | None = None,
          include_entities: bool = True) -> SceneState:
    entities = tuple(Entity(entity_id=entity_id, entity_type=EntityType.PERSON,
                            tracking_id=(tracking or {}).get(entity_id, entity_id)) for entity_id in values) if include_entities else ()
    observations = tuple(Observation(entity_id=entity_id, timestamp=timestamp, confidence=confidence,
                                    source="unit", attributes=attributes,
                                    bounding_box=BoundingBox(**box) if box else None)
                        for entity_id, attributes, confidence, box in (
                            (entity_id, item.get("attributes", {}), item.get("confidence", 1.0), item.get("box"))
                            for entity_id, item in values.items()))
    return SceneState(frame_id=f"frame-{timestamp}", timestamp=timestamp,
                      entities=entities, observations=observations)


def evaluate(condition: dict, current: SceneState, *, rule_id: str = "r1", subject_type: str | None = None,
             evaluator: RuleEvaluator | None = None):
    rule = compile_rule(RuleDefinition(rule_id=rule_id, condition=condition, subject_type=subject_type))
    return (evaluator or RuleEvaluator()).evaluate(rule, current)


def test_all_any_not_and_nested_logic() -> None:
    current = scene(0, {"p1": {"attributes": {"gesture": "open", "speed": 0.8}}})
    nested = {"kind": "ALL", "children": [
        {"kind": "ANY", "children": [pred("gesture", "closed"), pred("gesture", "open")]},
        {"kind": "NOT", "child": pred("speed", 0.2, operator="LESS_THAN")},
    ]}
    assert evaluate(nested, current)[0].matched
    assert not evaluate({"kind": "ALL", "children": [pred("gesture", "open"), pred("speed", 1.0, operator="GREATER_THAN")]}, current)[0].matched
    assert evaluate({"kind": "NOT", "child": pred("gesture", "closed")}, current)[0].matched


def test_scalar_and_semantic_operators() -> None:
    current = scene(1, {"p1": {"attributes": {"score": 0.9, "gesture": "wave", "pose": "standing",
                                                "movement": "walking", "elbow_angle": 90}}})
    for condition in (pred("score", 0.5, operator="GREATER_THAN"),
                      pred("score", 1.0, operator="LESS_THAN"),
                      pred("gesture", "wave", operator="GESTURE_IS"),
                      pred("pose", "standing", operator="POSE_IS"),
                      pred("movement", "walking", operator="MOVEMENT_IS"),
                      {"kind": "CONDITION", "operator": "ANGLE_BETWEEN", "entity_type": "person",
                       "attribute": "elbow_angle", "minimum": 80, "maximum": 100}):
        assert evaluate(condition, current)[0].matched


def test_positions_distances_and_presence() -> None:
    entities = (Entity(entity_id="hand", entity_type=EntityType.HAND),
                Entity(entity_id="object", entity_type=EntityType.OBJECT))
    observations = (Observation(entity_id="hand", timestamp=0, confidence=0.9, source="unit",
                                attributes={"gesture": "fist"},
                                bounding_box=BoundingBox(x_min=.1, y_min=.1, x_max=.2, y_max=.2)),
                    Observation(entity_id="object", timestamp=0, confidence=.95, source="unit",
                                bounding_box=BoundingBox(x_min=.25, y_min=.1, x_max=.35, y_max=.2)))
    current = SceneState(frame_id="f", timestamp=0, entities=entities, observations=observations)
    assert evaluate({"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"}, current)[0].matched
    assert evaluate({"kind": "CONDITION", "operator": "POSITION_INSIDE", "entity_type": "hand",
                     "region": [0, 0, .5, .5]}, current)[0].matched
    assert evaluate({"kind": "CONDITION", "operator": "POSITION_OUTSIDE", "entity_type": "hand",
                     "region": [.8, .8, 1, 1]}, current)[0].matched
    assert evaluate({"kind": "CONDITION", "operator": "DISTANCE_BELOW", "entity_type": "hand",
                     "other_entity_type": "object", "minimum": .3}, current)[0].matched
    assert evaluate({"kind": "CONDITION", "operator": "DISTANCE_ABOVE", "entity_type": "hand",
                     "other_entity_type": "object", "minimum": .01}, current)[0].matched


def test_tracked_entity_presence_requires_a_persistent_track_id():
    condition = {"kind": "CONDITION", "operator": "TRACKED_ENTITY_PRESENT", "entity_type": "hand"}
    def hand_scene(timestamp: float, tracking_id: str | None):
        entity = Entity(entity_id=f"hand-{timestamp}", entity_type=EntityType.HAND, tracking_id=tracking_id)
        observation = Observation(entity_id=entity.entity_id, timestamp=timestamp, confidence=.9, source="unit")
        return SceneState(frame_id=f"frame-{timestamp}", timestamp=timestamp,
                          entities=(entity,), observations=(observation,))
    evaluator = RuleEvaluator()
    rule = compile_rule(RuleDefinition(rule_id="tracked_hand", condition=condition))
    assert not evaluator.evaluate(rule, hand_scene(0, None))[0].matched
    assert evaluator.evaluate(rule, hand_scene(1, "track-7"))[0].matched


def test_object_counting_and_relationship_predicates() -> None:
    entities = (Entity(entity_id="person", entity_type=EntityType.PERSON),
                Entity(entity_id="object-a", entity_type=EntityType.OBJECT),
                Entity(entity_id="object-b", entity_type=EntityType.OBJECT))
    observations = tuple(Observation(entity_id=entity.entity_id, timestamp=0, confidence=.9, source="unit")
                        for entity in entities)
    relationship = Relationship(subject_id="person", object_id="object-a",
                                relationship_type=RelationshipType.NEAR, confidence=.9, source="unit")
    current = SceneState(frame_id="f", timestamp=0, entities=entities, observations=observations,
                         relationships=(relationship,))
    assert evaluate({"kind": "CONDITION", "operator": "COUNT_EQUALS", "entity_type": "object", "value": 2}, current)[0].matched
    assert evaluate({"kind": "CONDITION", "operator": "COUNT_GREATER_THAN", "entity_type": "object", "value": 1}, current)[0].matched
    assert evaluate({"kind": "CONDITION", "operator": "COUNT_LESS_THAN", "entity_type": "object", "value": 3}, current)[0].matched
    assert evaluate({"kind": "CONDITION", "operator": "RELATIONSHIP_IS", "entity_type": "person",
                     "other_entity_type": "object", "value": "near"}, current)[0].matched


def test_confidence_threshold_and_missing_observations() -> None:
    current = scene(0, {"p1": {"attributes": {"gesture": "wave"}, "confidence": .4}})
    condition = {"kind": "CONDITION", "operator": "GESTURE_IS", "entity_type": "person",
                 "value": "wave", "confidence_threshold": .7}
    assert not evaluate(condition, current)[0].matched
    empty = SceneState(frame_id="empty", timestamp=1)
    absent = evaluate({"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "person"}, empty)[0]
    assert not absent.matched and not absent.triggered


def test_hold_resets_when_required_observation_disappears() -> None:
    evaluator = RuleEvaluator()
    definition = RuleDefinition(rule_id="hold", subject_type="person", condition={
        "kind": "HOLD_FOR", "duration_seconds": 2,
        "child": pred("gesture", "fist")})
    rule = compile_rule(definition)
    assert not evaluator.evaluate(rule, scene(0, {"p1": {"attributes": {"gesture": "fist"}}}))[0].matched
    assert not evaluator.evaluate(rule, scene(1, {"p1": {"attributes": {}}}))[0].matched
    assert not evaluator.evaluate(rule, scene(2, {"p1": {"attributes": {"gesture": "fist"}}}))[0].matched
    assert evaluator.evaluate(rule, scene(4, {"p1": {"attributes": {"gesture": "fist"}}}))[0].matched


def test_default_event_is_rising_edge_and_edge_operators() -> None:
    evaluator = RuleEvaluator()
    rule = compile_rule(RuleDefinition(rule_id="edge", condition=pred("gesture", "wave")))
    assert evaluator.evaluate(rule, scene(0, {"p1": {"attributes": {"gesture": "wave"}}}))[0].triggered
    assert not evaluator.evaluate(rule, scene(1, {"p1": {"attributes": {"gesture": "wave"}}}))[0].triggered
    assert not evaluator.evaluate(rule, scene(2, {"p1": {"attributes": {"gesture": "none"}}}))[0].triggered
    assert evaluator.evaluate(rule, scene(3, {"p1": {"attributes": {"gesture": "wave"}}}))[0].triggered
    rising = {"kind": "RISING_EDGE", "child": pred("gesture", "wave")}
    falling = {"kind": "FALLING_EDGE", "child": pred("gesture", "wave")}
    assert evaluate(rising, scene(0, {"p1": {"attributes": {"gesture": "wave"}}}))[0].matched
    evaluator2 = RuleEvaluator()
    rule2 = compile_rule(RuleDefinition(rule_id="fall", condition=falling))
    assert not evaluator2.evaluate(rule2, scene(0, {"p1": {"attributes": {"gesture": "wave"}}}))[0].matched
    assert evaluator2.evaluate(rule2, scene(1, {"p1": {"attributes": {"gesture": "none"}}}))[0].triggered


def test_cooldown_blocks_repeated_rising_edges() -> None:
    evaluator = RuleEvaluator()
    rule = compile_rule(RuleDefinition(rule_id="cool", condition={
        "kind": "COOLDOWN", "duration_seconds": 5, "child": pred("active", True)}))
    assert evaluator.evaluate(rule, scene(0, {"p1": {"attributes": {"active": True}}}))[0].triggered
    evaluator.evaluate(rule, scene(1, {"p1": {"attributes": {"active": False}}}))
    assert not evaluator.evaluate(rule, scene(2, {"p1": {"attributes": {"active": True}}}))[0].triggered
    evaluator.evaluate(rule, scene(6, {"p1": {"attributes": {"active": False}}}))
    assert evaluator.evaluate(rule, scene(7, {"p1": {"attributes": {"active": True}}}))[0].triggered


def test_within_window_remains_true_until_window_expires() -> None:
    evaluator = RuleEvaluator()
    rule = compile_rule(RuleDefinition(rule_id="window", condition={
        "kind": "WITHIN", "duration_seconds": 2, "child": pred("gesture", "wave")}))
    assert evaluator.evaluate(rule, scene(0, {"p1": {"attributes": {"gesture": "wave"}}}))[0].matched
    assert evaluator.evaluate(rule, scene(1, {"p1": {"attributes": {"gesture": "none"}}}))[0].matched
    assert not evaluator.evaluate(rule, scene(3, {"p1": {"attributes": {"gesture": "none"}}}))[0].matched


def test_sequence_completion_and_timeout_reset() -> None:
    evaluator = RuleEvaluator()
    rule = compile_rule(RuleDefinition(rule_id="seq", condition={"kind": "SEQUENCE", "timeout_seconds": 2,
        "steps": [pred("gesture", "open"), pred("gesture", "closed")]}))
    assert not evaluator.evaluate(rule, scene(0, {"p1": {"attributes": {"gesture": "open"}}}))[0].matched
    assert evaluator.evaluate(rule, scene(1, {"p1": {"attributes": {"gesture": "closed"}}}))[0].triggered
    evaluator.reset()
    evaluator.evaluate(rule, scene(0, {"p1": {"attributes": {"gesture": "open"}}}))
    assert not evaluator.evaluate(rule, scene(3, {"p1": {"attributes": {"gesture": "closed"}}}))[0].matched


def test_independent_tracked_people_and_disappearing_subject_reset() -> None:
    evaluator = RuleEvaluator()
    rule = compile_rule(RuleDefinition(rule_id="person-hold", subject_type="person", condition={
        "kind": "HOLD_FOR", "duration_seconds": 2, "child": pred("gesture", "wave")}))
    first = scene(0, {"p1": {"attributes": {"gesture": "wave"}}, "p2": {"attributes": {"gesture": "none"}}},
                  tracking={"p1": "track-a", "p2": "track-b"})
    assert {result.scope_id: result.matched for result in evaluator.evaluate(rule, first)} == {"track-a": False, "track-b": False}
    second = scene(1, {"p1": {"attributes": {"gesture": "wave"}}, "p2": {"attributes": {"gesture": "wave"}}},
                   tracking={"p1": "track-a", "p2": "track-b"})
    assert {result.scope_id: result.matched for result in evaluator.evaluate(rule, second)} == {"track-a": False, "track-b": False}
    third = scene(2, {"p1": {"attributes": {"gesture": "wave"}}, "p2": {"attributes": {"gesture": "wave"}}},
                  tracking={"p1": "track-a", "p2": "track-b"})
    assert {result.scope_id: result.matched for result in evaluator.evaluate(rule, third)} == {"track-a": True, "track-b": False}
    evaluator.evaluate(rule, SceneState(frame_id="gone", timestamp=3))
    assert not evaluator.evaluate(rule, scene(4, {"p1": {"attributes": {"gesture": "wave"}}},
                                               tracking={"p1": "track-a"}))[0].matched


def test_temporal_state_is_isolated_by_stream() -> None:
    evaluator = RuleEvaluator()
    rule = compile_rule(RuleDefinition(rule_id="stream-hold", condition={
        "kind": "HOLD_FOR", "duration_seconds": 2, "child": pred("active", True)}))
    first = scene(0, {"p1": {"attributes": {"active": True}}})
    assert not evaluator.evaluate(rule, first, stream_id="camera-a")[0].matched
    assert not evaluator.evaluate(rule, scene(1, {"p1": {"attributes": {"active": True}}}),
                                  stream_id="camera-b")[0].matched
    assert evaluator.evaluate(rule, scene(2, {"p1": {"attributes": {"active": True}}}),
                              stream_id="camera-a")[0].matched
    assert not evaluator.evaluate(rule, scene(2, {"p1": {"attributes": {"active": True}}}),
                                  stream_id="camera-b")[0].matched


def test_temporal_gap_resets_history_and_explicit_reset_is_stream_scoped() -> None:
    evaluator = RuleEvaluator(max_gap_seconds=1.5)
    rule = compile_rule(RuleDefinition(rule_id="gap-hold", condition={
        "kind": "HOLD_FOR", "duration_seconds": 2, "child": pred("active", True)}))
    assert not evaluator.evaluate(rule, scene(0, {"p1": {"attributes": {"active": True}}}),
                                  stream_id="cam")[0].matched
    # A gap resets the hold start, even when the condition remains true.
    assert not evaluator.evaluate(rule, scene(2, {"p1": {"attributes": {"active": True}}}),
                                  stream_id="cam")[0].matched
    assert evaluator.evaluate(rule, scene(4, {"p1": {"attributes": {"active": True}}}),
                              stream_id="other")[0].matched is False
    evaluator.reset(rule_id="gap-hold", stream_id="cam")
    assert not evaluator.evaluate(rule, scene(5, {"p1": {"attributes": {"active": True}}}),
                                  stream_id="cam")[0].matched


def test_stream_and_gap_arguments_are_validated() -> None:
    for invalid_gap in (0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="max_gap_seconds"):
            RuleEvaluator(max_gap_seconds=invalid_gap)
    evaluator = RuleEvaluator()
    rule = compile_rule(RuleDefinition(rule_id="r", condition=pred("active", True)))
    with pytest.raises(ValueError, match="stream_id"):
        evaluator.evaluate(rule, scene(0, {"p": {"attributes": {"active": True}}}), stream_id="")


def test_relationship_scope_associates_parts_to_person() -> None:
    entities = (Entity(entity_id="p", entity_type=EntityType.PERSON, tracking_id="t"),
                Entity(entity_id="h", entity_type=EntityType.HAND, tracking_id="hand-t"))
    relationship = Relationship(subject_id="p", object_id="h", relationship_type=RelationshipType.PART_OF,
                                confidence=.9, source="unit")
    observations = (Observation(entity_id="h", timestamp=0, confidence=.9, source="unit",
                               attributes={"gesture": "fist"}),)
    current = SceneState(frame_id="f", timestamp=0, entities=entities, observations=observations,
                         relationships=(relationship,))
    rule = compile_rule(RuleDefinition(rule_id="hand", subject_type="person", condition=pred("gesture", "fist", "hand")))
    evaluator_result = RuleEvaluator().evaluate(rule, current)
    assert evaluator_result[0].matched
    assert evaluator_result[0].evidence_entity_ids == ("h",)


def test_invalid_rule_definitions_and_missing_registry_handler() -> None:
    with pytest.raises(ValidationError):
        RuleDefinition(rule_id="bad", condition={"kind": "ALL", "children": []})
    with pytest.raises(ValidationError):
        RuleDefinition(rule_id="bad", condition={"kind": "CONDITION", "operator": "NOPE"})
    with pytest.raises(ValidationError):
        RuleDefinition(rule_id="bad", condition={"kind": "CONDITION", "operator": "POSITION_INSIDE",
                                                  "entity_type": "person", "region": [0, 0, 2, 1]})
    with pytest.raises(ValidationError):
        RuleDefinition(rule_id="bad", condition={"kind": "CONDITION", "operator": "COUNT_EQUALS",
                                                  "entity_type": "object", "value": -1})
    registry = ConditionRegistry()
    with pytest.raises(ValueError, match="No condition handler"):
        registry.get(next(iter(__import__("universal_vision.rules.schema", fromlist=["RuleOperator"]).RuleOperator)))


def test_confidence_threshold_is_applied_from_rule_and_operator() -> None:
    rule = compile_rule(RuleDefinition(rule_id="confidence", confidence_threshold=.8,
                                       condition=pred("gesture", "wave")))
    result = RuleEvaluator().evaluate(rule, scene(0, {"p1": {"attributes": {"gesture": "wave"}, "confidence": .7}}))
    assert not result[0].matched

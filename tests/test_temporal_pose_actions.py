from universal_vision.recognition.raised_hands import (
    RaisedHandRecognitionResult, RaisedHandSideResult, RaisedHandStatus,
)
from universal_vision.recognition.temporal_pose_actions import (
    PoseActionEventType, PoseActionState, TemporalPoseActionConfig,
    TemporalPoseActionRecognizer,
)
from universal_vision.config import VisionConfig
from universal_vision.rules.schema import ConditionDefinition, RuleDefinition
from universal_vision.rules.compiler import compile_rule
from universal_vision.rules.evaluator import RuleEvaluator
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Observation
from universal_vision.scene.scene_state import SceneState


def observation(t, left, right="NO_MATCH", *, entity="e1", track="t1", stream="s1"):
    side = lambda status: RaisedHandSideResult(status=RaisedHandStatus(status), minimum_vertical_margin=.05)
    return RaisedHandRecognitionResult(entity_id=entity, tracking_id=track, stream_id=stream,
        left_hand=side(left), right_hand=side(right), classification="UNKNOWN", status="UNKNOWN",
        condition_results=(), source="synthetic", topology_id="pose_33", coordinate_space="normalized_image",
        minimum_landmark_confidence=.5, minimum_landmark_visibility=.5)


def process(recognizer, t, left, right="NO_MATCH", **ids):
    return recognizer.process_frame(t, [observation(t, left, right, **ids)], stream_id=ids.get("stream", "s1"))


def test_debounced_transition_and_baseline():
    r = TemporalPoseActionRecognizer(TemporalPoseActionConfig(minimum_consecutive_observations=2))
    assert not process(r, 0, "NO_MATCH").events
    assert not process(r, .1, "NO_MATCH").events
    assert not process(r, .2, "MATCH").events
    result = process(r, .3, "MATCH")
    assert [e.event_type for e in result.events] == [PoseActionEventType.RAISING_HAND]
    assert result.results[0].left.current_stable_state == PoseActionState.MATCH
    assert not process(r, .4, "MATCH").events


def test_unknown_breaks_continuity_and_requires_new_baseline():
    r = TemporalPoseActionRecognizer(TemporalPoseActionConfig(minimum_consecutive_observations=1))
    process(r, 0, "MATCH")
    result = process(r, .1, "UNKNOWN")
    assert result.events[0].event_type == PoseActionEventType.ACTION_INTERRUPTED
    result = process(r, .2, "NO_MATCH")
    assert not result.events
    assert result.results[0].left.current_stable_state == PoseActionState.NO_MATCH


def test_independent_sides_and_streams():
    r = TemporalPoseActionRecognizer(TemporalPoseActionConfig(minimum_consecutive_observations=1))
    process(r, 0, "NO_MATCH", "MATCH")
    result = process(r, .1, "MATCH", "MATCH")
    assert [e.side.value for e in result.events] == ["LEFT"]
    other = process(r, .2, "NO_MATCH", "NO_MATCH", track="t2")
    assert other.results[0].left.current_stable_state == PoseActionState.NO_MATCH


def test_gap_and_timestamp_interrupt():
    r = TemporalPoseActionRecognizer(TemporalPoseActionConfig(minimum_consecutive_observations=2,
        maximum_observation_gap_seconds=.5))
    process(r, 0, "NO_MATCH")
    process(r, .1, "MATCH")
    result = process(r, 1, "MATCH")
    assert not any(e.event_type == PoseActionEventType.RAISING_HAND for e in result.events)
    duplicate = process(r, 1, "MATCH")
    assert duplicate.results[0].left.current_stable_state is None


def test_event_json_serialization():
    r = TemporalPoseActionRecognizer(TemporalPoseActionConfig(minimum_consecutive_observations=1))
    process(r, 0, "NO_MATCH")
    event = process(r, .1, "MATCH").events[0]
    payload = event.model_dump(mode="json")
    assert payload["entity_id"] == "e1" and payload["side"] == "LEFT"
    assert payload["source_metadata"]["topology_id"] == "pose_33"


def test_configuration_and_strict_action_rule_validation():
    assert TemporalPoseActionConfig().minimum_consecutive_observations == 3
    assert VisionConfig.model_fields["temporal_pose_actions"].default is False
    good = ConditionDefinition(kind="CONDITION", operator="POSE_ACTION", entity_type="body",
                               value="RAISING_HAND", attribute="LEFT")
    RuleDefinition(rule_id="raise", condition=good)
    try:
        ConditionDefinition(kind="CONDITION", operator="POSE_ACTION", entity_type="body",
                            value="WAVING")
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported temporal pose actions must be rejected")


def test_action_rule_evaluation_and_stream_reset():
    r = TemporalPoseActionRecognizer(TemporalPoseActionConfig(minimum_consecutive_observations=1))
    process(r, 0, "NO_MATCH")
    action = process(r, .1, "MATCH").results[0]
    entity = Entity(entity_id="e1", entity_type=EntityType.BODY, tracking_id="t1")
    obs = Observation(entity_id="e1", timestamp=.1, source="synthetic",
        attributes={"temporal_pose_actions": action.model_dump(mode="json")})
    scene = SceneState(frame_id="f1", timestamp=.1, entities=(entity,), observations=(obs,))
    rule = RuleDefinition(rule_id="raise_left", condition=ConditionDefinition(kind="CONDITION",
        operator="POSE_ACTION", entity_type="body", value="RAISING_HAND", attribute="LEFT"))
    result = RuleEvaluator().evaluate(compile_rule(rule), scene)
    assert result[0].matched
    interrupted = r.reset_stream("s1")
    assert interrupted and all(event.event_type == PoseActionEventType.ACTION_INTERRUPTED for event in interrupted)

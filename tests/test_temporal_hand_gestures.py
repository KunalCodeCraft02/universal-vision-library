from __future__ import annotations

import json
from io import StringIO

import pytest

from universal_vision.recognition.hand_gestures import (
    GestureRecognitionStatus, GestureUnknownReason, HandGesture, HandGestureRecognitionResult,
)
from universal_vision.recognition.temporal_hand_gestures import (
    TemporalGestureEventType, TemporalGestureState, TemporalHandGestureConfig,
    TemporalHandGestureRecognizer, TemporalInterruptionReason,
)


def static_results(gesture=None, *, unknown=(), tracking="t1", stream="s1", hand="h1"):
    unknown = set(unknown)
    items = []
    for candidate in HandGesture:
        status = (GestureRecognitionStatus.MATCH if candidate == gesture else
                  GestureRecognitionStatus.UNKNOWN if candidate in unknown else
                  GestureRecognitionStatus.NO_MATCH)
        items.append(HandGestureRecognitionResult(
            hand_id=hand, tracking_id=tracking, stream_id=stream, handedness="Right",
            gesture=candidate, status=status, required_finger_states={}, ignored_fingers=(),
            matched_conditions=(), unmet_conditions=("candidate not matched",) if status != GestureRecognitionStatus.MATCH else (),
            reason=(None if status == GestureRecognitionStatus.MATCH else
                    GestureUnknownReason.REQUIRED_STATE_UNKNOWN if status == GestureRecognitionStatus.UNKNOWN else
                    GestureUnknownReason.REQUIRED_STATE_MISMATCH),
            source_feature_metadata={"topology_id": "hand_21", "finger_states": {"index": "EXTENDED"}},
        ))
    return items


def event_types(frame):
    return [event.event_type for event in frame.events]


def recognizer(*, observations=3, hold=1.0, gap=0.5):
    return TemporalHandGestureRecognizer(TemporalHandGestureConfig(
        minimum_consecutive_observations=observations,
        hold_duration_seconds=hold,
        maximum_observation_gap_seconds=gap,
    ))


def feed(rec, t, gesture=None, **kwargs):
    return rec.process_frame(t, static_results(gesture, **kwargs), stream_id=kwargs.get("stream", "s1"))


def test_one_frame_candidate_does_not_start_and_debounce_uses_candidate_start():
    rec = recognizer()
    first = feed(rec, 0.0, HandGesture.PEACE_SIGN)
    assert event_types(first) == []
    assert first.results[0].pending_candidate == HandGesture.PEACE_SIGN
    assert first.results[0].stable_start_timestamp is None
    feed(rec, 0.1, HandGesture.PEACE_SIGN)
    confirmed = feed(rec, 0.2, HandGesture.PEACE_SIGN)
    event = confirmed.events[0]
    assert event.event_type == TemporalGestureEventType.GESTURE_STARTED
    assert event.candidate_start_timestamp == 0.0
    assert event.confirmation_timestamp == 0.2
    assert confirmed.results[0].stable_start_timestamp == 0.0


def test_candidate_replacement_unknown_and_neutral_reset_pending():
    rec = recognizer()
    feed(rec, 0.0, HandGesture.PEACE_SIGN)
    feed(rec, 0.1, HandGesture.PEACE_SIGN)
    replaced = feed(rec, 0.2, HandGesture.POINTING)
    assert replaced.results[0].pending_candidate == HandGesture.POINTING
    assert replaced.results[0].consecutive_observations == 1
    unknown = rec.process_frame(0.3, static_results(None, unknown=(HandGesture.PEACE_SIGN,)), stream_id="s1")
    assert unknown.results[0].state == TemporalGestureState.UNKNOWN
    assert unknown.results[0].interruption_reason == TemporalInterruptionReason.UNKNOWN_OBSERVATION
    feed(rec, 0.4, HandGesture.PEACE_SIGN)
    neutral = feed(rec, 0.5, None)
    assert neutral.results[0].state == TemporalGestureState.NO_GESTURE
    assert neutral.results[0].pending_candidate is None
    assert event_types(neutral) == []


def test_all_unknown_static_candidates_are_not_neutral():
    rec = recognizer()
    out = rec.process_frame(0, static_results(None, unknown=tuple(HandGesture)), stream_id="s1")
    assert out.results[0].state == TemporalGestureState.UNKNOWN
    assert out.results[0].interruption_reason == TemporalInterruptionReason.UNKNOWN_OBSERVATION


def test_multiple_matches_and_incomplete_static_candidate_set_are_unknown():
    rec = recognizer()
    values = static_results(HandGesture.PEACE_SIGN)
    pointing_index = next(i for i, item in enumerate(values) if item.gesture == HandGesture.POINTING)
    values[pointing_index] = values[pointing_index].model_copy(update={
        "status": GestureRecognitionStatus.MATCH, "reason": None, "unmet_conditions": ()})
    ambiguous = rec.process_frame(0, values, stream_id="s1")
    assert ambiguous.results[0].state == TemporalGestureState.UNKNOWN
    incomplete = rec.process_frame(.1, static_results(HandGesture.PEACE_SIGN)[:2], stream_id="s1")
    assert incomplete.results[0].state == TemporalGestureState.UNKNOWN


def test_known_neutral_ends_confirmed_gesture_and_neutral_to_gesture_starts():
    rec = recognizer(observations=2)
    feed(rec, 0, HandGesture.PEACE_SIGN)
    started = feed(rec, .1, HandGesture.PEACE_SIGN)
    assert event_types(started) == [TemporalGestureEventType.GESTURE_STARTED]
    ended = feed(rec, .2, None)
    assert event_types(ended) == [TemporalGestureEventType.GESTURE_ENDED]
    assert ended.events[0].gesture == HandGesture.PEACE_SIGN
    feed(rec, .3, HandGesture.OPEN_PALM)
    new = feed(rec, .4, HandGesture.OPEN_PALM)
    assert event_types(new) == [TemporalGestureEventType.GESTURE_STARTED]


@pytest.mark.parametrize("old,new", [
    (HandGesture.PEACE_SIGN, HandGesture.OPEN_PALM),
    (HandGesture.OPEN_PALM, HandGesture.POINTING),
    (HandGesture.POINTING, HandGesture.PEACE_SIGN),
])
def test_confirmed_gesture_transitions_emit_changed(old, new):
    rec = recognizer(observations=2)
    feed(rec, 0, old)
    feed(rec, .1, old)
    feed(rec, .2, new)
    changed = feed(rec, .3, new)
    assert event_types(changed) == [TemporalGestureEventType.GESTURE_CHANGED]
    assert changed.events[0].previous_gesture == old
    assert changed.events[0].new_gesture == new


def test_one_frame_alternate_does_not_transition_and_unknown_interrupts_active():
    rec = recognizer(observations=2)
    feed(rec, 0, HandGesture.PEACE_SIGN)
    feed(rec, .1, HandGesture.PEACE_SIGN)
    alternate = feed(rec, .2, HandGesture.OPEN_PALM)
    assert TemporalGestureEventType.GESTURE_CHANGED not in event_types(alternate)
    uncertain = rec.process_frame(.3, static_results(None, unknown=(HandGesture.POINTING,)), stream_id="s1")
    assert event_types(uncertain) == [TemporalGestureEventType.GESTURE_INTERRUPTED]
    assert uncertain.events[0].reason_code == TemporalInterruptionReason.UNKNOWN_OBSERVATION
    assert uncertain.events[0].new_gesture == HandGesture.OPEN_PALM
    assert uncertain.results[0].current_gesture is None


def test_hold_uses_timestamps_and_emits_once():
    rec = recognizer(observations=2, hold=1.0, gap=3.0)
    feed(rec, 0.0, HandGesture.PEACE_SIGN)
    started = feed(rec, 2.0, HandGesture.PEACE_SIGN)
    assert started.events[0].event_type == TemporalGestureEventType.GESTURE_STARTED
    assert started.results[0].confirmation_timestamp == 2.0
    before = feed(rec, 2.9, HandGesture.PEACE_SIGN)
    assert before.results[0].hold_duration_seconds == pytest.approx(.9)
    assert event_types(before) == []
    eligible = feed(rec, 3.0, HandGesture.PEACE_SIGN)
    assert event_types(eligible) == [TemporalGestureEventType.GESTURE_HELD]
    assert eligible.events[0].hold_duration_seconds == pytest.approx(1.0)
    later = feed(rec, 3.2, HandGesture.PEACE_SIGN)
    assert event_types(later) == []
    assert later.results[0].hold_event_emitted


def test_transition_restarts_hold_clock_and_unknown_never_extends_it():
    rec = recognizer(observations=2, hold=1.0, gap=2.0)
    feed(rec, 0, HandGesture.PEACE_SIGN); feed(rec, .1, HandGesture.PEACE_SIGN)
    feed(rec, .2, HandGesture.OPEN_PALM)
    changed = feed(rec, .3, HandGesture.OPEN_PALM)
    assert changed.results[0].confirmation_timestamp == .3
    held = rec.process_frame(1.3, static_results(HandGesture.OPEN_PALM), stream_id="s1")
    assert event_types(held) == [TemporalGestureEventType.GESTURE_HELD]
    uncertain = rec.process_frame(1.4, static_results(None, unknown=(HandGesture.PEACE_SIGN,)), stream_id="s1")
    assert event_types(uncertain) == [TemporalGestureEventType.GESTURE_INTERRUPTED]
    assert uncertain.results[0].hold_duration_seconds == 0


def test_gap_and_missing_observation_interrupt_instead_of_extending_hold():
    rec = recognizer(observations=2, hold=1, gap=.5)
    feed(rec, 0, HandGesture.PEACE_SIGN); feed(rec, .1, HandGesture.PEACE_SIGN)
    gap = feed(rec, .8, HandGesture.PEACE_SIGN)
    assert event_types(gap) == [TemporalGestureEventType.GESTURE_INTERRUPTED]
    assert gap.events[0].reason_code == TemporalInterruptionReason.TIMESTAMP_DISCONTINUITY
    assert gap.results[0].current_gesture is None
    feed(rec, .9, HandGesture.PEACE_SIGN)
    feed(rec, 1.0, HandGesture.PEACE_SIGN)
    absent = rec.process_frame(1.1, [], stream_id="s1")
    assert event_types(absent) == [TemporalGestureEventType.GESTURE_INTERRUPTED]
    assert absent.events[0].reason_code == TemporalInterruptionReason.HAND_NOT_DETECTED


def test_duplicate_and_out_of_order_timestamps_interrupt_and_do_not_accrue_hold():
    rec = recognizer(observations=2)
    feed(rec, 1.0, HandGesture.PEACE_SIGN); feed(rec, 1.1, HandGesture.PEACE_SIGN)
    duplicate = feed(rec, 1.1, HandGesture.PEACE_SIGN)
    assert duplicate.events[0].reason_code == TemporalInterruptionReason.DUPLICATE_TIMESTAMP
    assert duplicate.results[0].state == TemporalGestureState.UNKNOWN
    out_of_order = feed(rec, .9, HandGesture.PEACE_SIGN)
    assert out_of_order.results[0].interruption_reason == TemporalInterruptionReason.OUT_OF_ORDER_TIMESTAMP


def test_tracking_stream_and_person_states_are_isolated_and_identity_preserved():
    rec = recognizer(observations=2)
    a0 = static_results(HandGesture.PEACE_SIGN, tracking="a", stream="s1", hand="entity-a0")
    b0 = static_results(HandGesture.POINTING, tracking="b", stream="s1", hand="entity-b0")
    rec.process_frame(0, a0 + b0, stream_id="s1")
    a1 = static_results(HandGesture.PEACE_SIGN, tracking="a", stream="s1", hand="entity-a1")
    b1 = static_results(HandGesture.POINTING, tracking="b", stream="s1", hand="entity-b1")
    both = rec.process_frame(.1, a1 + b1, stream_id="s1")
    assert {r.current_gesture for r in both.results} == {HandGesture.PEACE_SIGN, HandGesture.POINTING}
    assert {r.hand_id for r in both.results} == {"entity-a1", "entity-b1"}
    # A second stream with the same native tracking text is a distinct state.
    second_stream = rec.process_frame(.2, static_results(HandGesture.OPEN_PALM, tracking="a", stream="s2"), stream_id="s2")
    assert second_stream.results[0].pending_candidate == HandGesture.OPEN_PALM
    # Track replacement interrupts old state; it cannot inherit confirmation.
    replacement = rec.process_frame(.2, static_results(HandGesture.PEACE_SIGN, tracking="new", stream="s1"), stream_id="s1")
    assert any(e.reason_code == TemporalInterruptionReason.HAND_NOT_DETECTED for e in replacement.events)
    assert replacement.results[0].current_gesture is None


def test_missing_tracking_or_stream_does_not_create_cross_frame_continuity():
    rec = recognizer()
    missing_track = rec.process_frame(0, static_results(HandGesture.PEACE_SIGN, tracking=None), stream_id="s1")
    assert missing_track.results[0].interruption_reason == TemporalInterruptionReason.MISSING_TRACKING_ID
    assert len(missing_track.results[0].source_gesture_results) == 3
    missing_stream = rec.process_frame(0, static_results(HandGesture.PEACE_SIGN, stream=None), stream_id=None)
    assert missing_stream.results[0].interruption_reason == TemporalInterruptionReason.MISSING_STREAM_ID
    assert not missing_track.events and not missing_stream.events


def test_duplicate_tracking_identity_never_combines_two_frame_entities():
    rec = recognizer()
    duplicate_identity = (static_results(HandGesture.PEACE_SIGN, hand="entity-a")
                          + static_results(HandGesture.POINTING, hand="entity-b"))
    out = rec.process_frame(0, duplicate_identity, stream_id="s1")
    assert {result.hand_id for result in out.results} == {"entity-a", "entity-b"}
    assert all(result.current_gesture is None for result in out.results)
    assert all(result.interruption_reason == TemporalInterruptionReason.TRACKING_ID_COLLISION
               for result in out.results)
    assert all(len(result.source_gesture_results) == 3 for result in out.results)


def test_explicit_reset_and_stream_finish_interrupt_state_and_allow_reuse():
    rec = recognizer(observations=1)
    started = feed(rec, .1, HandGesture.PEACE_SIGN)
    assert event_types(started) == [TemporalGestureEventType.GESTURE_STARTED]
    reset = rec.reset_stream("s1")
    assert reset[0].reason_code == TemporalInterruptionReason.EXPLICIT_RESET
    reused = feed(rec, .2, HandGesture.POINTING)
    assert event_types(reused) == [TemporalGestureEventType.GESTURE_STARTED]
    ended = rec.finish_stream("s1")
    assert ended[0].reason_code == TemporalInterruptionReason.STREAM_ENDED
    assert rec.finish() == ()


def test_source_static_results_and_event_models_are_json_serializable():
    rec = recognizer(observations=1)
    result = feed(rec, .25, HandGesture.PEACE_SIGN)
    payload = result.model_dump(mode="json")
    json.dumps(payload, allow_nan=False)
    assert payload["results"][0]["source_gesture_results"][0]["gesture"] == "PEACE_SIGN"
    assert payload["events"][0]["event_type"] == "GESTURE_STARTED"
    with pytest.raises(TypeError):
        result.events[0].source_metadata[0]["finger_states"]["index"] = "FOLDED"
    with pytest.raises(ValueError):
        TemporalHandGestureConfig(minimum_consecutive_observations=0)


def test_temporal_rule_conditions_evaluate_scene_snapshots_and_events():
    from universal_vision.rules.compiler import compile_rule
    from universal_vision.rules.evaluator import RuleEvaluator
    from universal_vision.scene.entities import Entity, EntityType
    from universal_vision.scene.observations import Observation
    from universal_vision.scene.scene_state import SceneState

    entity = Entity(entity_id="hand-frame", entity_type=EntityType.HAND, tracking_id="track-1")
    attributes = {"temporal_gesture_recognition": {
        "current_gesture": "PEACE_SIGN", "stable": True,
        "hold_duration_seconds": 1.25,
        "events": [
            {"event_type": "GESTURE_CHANGED", "previous_gesture": "POINTING", "new_gesture": "PEACE_SIGN"},
            {"event_type": "GESTURE_ENDED", "gesture": "OPEN_PALM"},
            {"event_type": "GESTURE_INTERRUPTED", "reason_code": "UNKNOWN_OBSERVATION"},
        ],
    }}
    scene = SceneState(frame_id="f1", timestamp=2.0, entities=(entity,),
                       observations=(Observation(entity_id=entity.entity_id, timestamp=2.0,
                                                confidence=.9, source="test", attributes=attributes),))
    evaluator = RuleEvaluator()
    for index, condition in enumerate((
        {"kind": "CONDITION", "operator": "HAND_GESTURE_STABLE", "entity_type": "hand", "value": "PEACE_SIGN"},
        {"kind": "CONDITION", "operator": "HAND_GESTURE_CHANGED", "entity_type": "hand", "value": "POINTING->PEACE_SIGN"},
        {"kind": "CONDITION", "operator": "HAND_GESTURE_ENDED", "entity_type": "hand", "value": "OPEN_PALM"},
        {"kind": "CONDITION", "operator": "HAND_GESTURE_INTERRUPTED", "entity_type": "hand",
         "value": "UNKNOWN_OBSERVATION"},
        {"kind": "CONDITION", "operator": "HAND_GESTURE_INTERRUPTED", "entity_type": "hand", "value": "ANY"},
    )):
        compiled = compile_rule({"rule_id": f"rule-{index}", "condition": condition})
        assert evaluator.evaluate(compiled, scene)[0].matched
    hold_rule = compile_rule({"rule_id": "hold-rule", "condition": {"kind": "HOLD_FOR",
        "duration_seconds": 1.0, "child": {"kind": "CONDITION", "operator": "HAND_GESTURE_STABLE",
        "entity_type": "hand", "value": "PEACE_SIGN"}}})
    evaluator = RuleEvaluator()
    assert not evaluator.evaluate(hold_rule, scene)[0].matched
    later = scene.model_copy(update={"frame_id": "f2", "timestamp": 3.1,
        "observations": (scene.observations[0].model_copy(update={"timestamp": 3.1}),)})
    assert evaluator.evaluate(hold_rule, later)[0].matched


def test_temporal_rule_values_are_closed_and_require_hand_entity():
    from pydantic import ValidationError
    from universal_vision.rules.schema import ConditionDefinition

    base = {"kind": "CONDITION", "operator": "HAND_GESTURE_CHANGED", "entity_type": "hand",
            "value": "PEACE_SIGN->OPEN_PALM"}
    assert ConditionDefinition.model_validate(base).value == "PEACE_SIGN->OPEN_PALM"
    for update in ({"entity_type": "body"}, {"value": "PEACE_SIGN->CLOSED_FIST"}, {"value": "PEACE_SIGN"}):
        with pytest.raises(ValidationError):
            ConditionDefinition.model_validate({**base, **update})


def test_temporal_jsonl_logs_snapshots_and_callback_events():
    from universal_vision.events.models import VisionEvent
    from universal_vision.recognition.hand_validation import TemporalHandGestureJSONL
    from universal_vision.scene.entities import Entity, EntityType
    from universal_vision.scene.observations import Observation
    from universal_vision.scene.scene_state import SceneState

    output = StringIO()
    logger = TemporalHandGestureJSONL(output)
    recognizer_ = recognizer(observations=1)
    frame_result = feed(recognizer_, .25, HandGesture.PEACE_SIGN)
    entity = Entity(entity_id="h1", entity_type=EntityType.HAND, tracking_id="t1")
    result = frame_result.results[0].model_dump(mode="json")
    scene = SceneState(frame_id="f1", timestamp=.25, entities=(entity,), observations=(
        Observation(entity_id="h1", timestamp=.25, confidence=.9, source="test",
                    attributes={"temporal_gesture_recognition": result}),))
    logger.record_scene(1, scene)
    event = VisionEvent(event_id="e1", name="GESTURE_STARTED", timestamp=.25,
                        entity_ids=("h1",), data=frame_result.events[0].model_dump(mode="json"))
    logger.record_event(event)
    lines = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [line["record_type"] for line in lines] == ["snapshot", "event"]
    assert lines[0]["result"]["current_gesture"] == "PEACE_SIGN"
    assert lines[1]["event"]["name"] == "GESTURE_STARTED"


def test_perception_manager_enriches_existing_hand_scene_without_new_detection():
    import numpy as np
    from universal_vision.perception.frames import Frame
    from universal_vision.perception.manager import PerceptionManager
    from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
    from universal_vision.recognition.hand_features import (
        FingerName, FingerState, HandFeatureRecognitionResult,
    )
    from universal_vision.recognition.hand_gestures import HandGestureRecognizer
    from universal_vision.recognition.temporal_hand_gestures import TemporalHandGestureRecognizer
    from universal_vision.scene.entities import EntityType
    from universal_vision.scene.observations import BoundingBox

    class FakeBackend:
        name = "hand_source"
        def initialize(self): pass
        def process_frame(self, frame):
            return DetectionBatch((Detection(EntityType.HAND, "hand", .9,
                BoundingBox(x_min=.2, y_min=.2, x_max=.5, y_max=.8),
                attributes={"handedness": "Right"}, source=self.name),))
        def get_capabilities(self):
            return DetectorCapabilities(entity_types=frozenset({EntityType.HAND}),
                landmarks=True, bounding_boxes=True, features=frozenset({"hands.landmarks"}))
        def close(self): pass

    class FakeFeatures:
        def recognize(self, entity, observation, **kwargs):
            states = {FingerName.THUMB: FingerState.UNKNOWN, FingerName.INDEX: FingerState.EXTENDED,
                      FingerName.MIDDLE: FingerState.EXTENDED, FingerName.RING: FingerState.FOLDED,
                      FingerName.PINKY: FingerState.FOLDED}
            return HandFeatureRecognitionResult(
                entity_id=entity.entity_id, tracking_id=entity.tracking_id, handedness="Right",
                finger_states=states, joint_angles={}, geometry_quality={}, source="fake",
                topology_id="hand_21", supported_topology=True, coordinate_space="normalized_image",
                per_landmark_confidence_available=False,
            )

    manager = PerceptionManager(hand_feature_recognizer=FakeFeatures(),
        hand_gesture_recognizer=HandGestureRecognizer(),
        temporal_hand_gesture_recognizer=recognizer(observations=3))
    manager.register(FakeBackend()); manager.enable("hand_source")
    scenes = []
    for index in range(3):
        frame = Frame(np.zeros((10, 10, 3), dtype=np.uint8), f"f{index}", index * .1,
                      stream_id="stream-a")
        scenes.append(manager.process_frame(frame))
    attr = scenes[-1].observations[0].attributes
    assert attr["static_gestures"]["PEACE_SIGN"]["status"] == "MATCH"
    assert attr["temporal_gesture_recognition"]["current_gesture"] == "PEACE_SIGN"
    assert manager.temporal_hand_gesture_events[0].event_type == TemporalGestureEventType.GESTURE_STARTED
    manager.close()


def test_temporal_events_route_through_existing_vision_callback_registry():
    import universal_vision as uv
    rec = recognizer(observations=1)
    event = feed(rec, .25, HandGesture.PEACE_SIGN).events[0]
    vision = uv.create(config={"rule": {"rule_id": "hands", "condition": {
        "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"}},
        "modules": ["hands"], "hand_temporal_gestures": True})
    received = []
    vision.on("GESTURE_STARTED", received.append)
    dispatched = vision._engine.dispatch_temporal_events((event,))
    vision._engine._callback_queue.join()
    assert len(dispatched) == len(received) == 1
    assert received[0].name == "GESTURE_STARTED"
    assert received[0].data["tracking_id"] == "t1"
    vision.stop()

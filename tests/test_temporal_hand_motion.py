import pytest

from universal_vision.recognition.temporal_hand_motion import (
    HandMotionEventType, HandMotionState, TemporalHandMotionConfig, TemporalHandMotionRecognizer,
)
from universal_vision.perception.manager import PerceptionManager
from universal_vision.api import Vision
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Landmark, Observation
from universal_vision.scene.scene_state import SceneState
from universal_vision.rules.compiler import compile_rule
from universal_vision.rules.evaluator import RuleEvaluator
from universal_vision.rules.schema import RuleDefinition
from universal_vision.config import VisionConfig
from universal_vision.recognition.temporal_hand_motion import TemporalHandMotionJSONL
from io import StringIO


def sample(x, t, *, track="track", entity="hand", stream="cam", hand="Left", valid=True):
    names = ("wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_mcp", "index_pip", "index_dip", "index_tip",
             "middle_mcp", "middle_pip", "middle_dip", "middle_tip", "ring_mcp", "ring_pip", "ring_dip", "ring_tip", "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip")
    coords = {n: (0.5, 0.6) for n in names}
    coords.update({"wrist": (0.5, .7), "index_mcp": (.56, .6), "middle_mcp": (.5, .58), "pinky_mcp": (.44, .6)})
    landmarks = tuple(Landmark(name=n, x=min(.99, max(.01, coords[n][0] + (x if n not in {"index_mcp", "pinky_mcp"} else 0))), y=coords[n][1]) for n in names)
    if not valid: landmarks = landmarks[:-1]
    obs = Observation(entity_id=entity, timestamp=t, source="synthetic", attributes={"coordinate_space":"normalized_image", "image_dimensions":(640,480), "handedness":hand}, landmarks=landmarks, landmark_topology="hand_21")
    return Entity(entity_id=entity, entity_type=EntityType.HAND, tracking_id=track), obs


def run(xs, *, recognizer=None, interval=.1, **kwargs):
    recognizer = recognizer or TemporalHandMotionRecognizer()
    output=[]
    for i,x in enumerate(xs):
        e,o=sample(x/640, i*interval, **kwargs)
        output.append(recognizer.process_frame(o.timestamp, [(e,o)], stream_id="cam"))
    return recognizer, output


def test_stationary_jitter_and_single_excursion_do_not_wave():
    for xs in ([0]*15, [0, .002, -.002, .003, 0]*3, [0, 100, 100, 100], [0, 100, 0]):
        _, frames = run(xs)
        assert not any(event.event_type == HandMotionEventType.WAVING_STARTED for frame in frames for event in frame.events)


def test_initial_motion_candidate_reports_collecting_state_before_first_reversal():
    recognizer=TemporalHandMotionRecognizer()
    e,o=sample(0,0)
    assert recognizer.process_frame(0,[(e,o)],stream_id="cam").results[0].state==HandMotionState.IDLE
    e,o=sample(100/640,.1)
    result=recognizer.process_frame(.1,[(e,o)],stream_id="cam").results[0]
    assert result.state==HandMotionState.COLLECTING_MOTION
    assert result.direction_reversal_count==0


def test_repeated_alternating_motion_confirms_once_and_end_after_inactivity():
    recognizer=TemporalHandMotionRecognizer()
    frames=[]
    for i,x in enumerate([0,100,0,100,0,100,0,0,0,0,0,0,0,0,0,0]):
        e,o=sample(x/640,i*.1)
        frames.append(recognizer.process_frame(o.timestamp,[(e,o)],stream_id="cam"))
    events=[event for frame in frames for event in frame.events]
    assert [event.event_type for event in events].count(HandMotionEventType.WAVING_STARTED)==1
    assert [event.event_type for event in events].count(HandMotionEventType.WAVING_ENDED)==1
    assert events[0].handedness == "LEFT"


def test_end_waits_for_reliable_inactivity_and_clears_activation_identity():
    recognizer=TemporalHandMotionRecognizer()
    events=[]
    positions=[0,100,0,100,0]
    for i,x in enumerate(positions):
        e,o=sample(x/640,i*.1)
        events.extend(recognizer.process_frame(i*.1,[(e,o)],stream_id="cam").events)
    e,o=sample(0,.5)
    assert recognizer.process_frame(.5,[(e,o)],stream_id="cam").events==()
    for i in range(6,13):
        e,o=sample(0,i*.1)
        events.extend(recognizer.process_frame(i*.1,[(e,o)],stream_id="cam").events)
    starts=[event for event in events if event.event_type==HandMotionEventType.WAVING_STARTED]
    ends=[event for event in events if event.event_type==HandMotionEventType.WAVING_ENDED]
    assert len(starts)==1
    assert len(ends)==1
    assert starts[0].candidate_start_timestamp==pytest.approx(.1)
    assert starts[0].confirmation_timestamp==pytest.approx(.4)
    assert ends[0].timestamp==pytest.approx(1.2)
    assert ends[0].wave_start_timestamp==pytest.approx(.1)
    assert ends[0].end_timestamp==pytest.approx(1.2)
    assert ends[0].active_duration_seconds==pytest.approx(1.1)
    for i in (13,14):
        e,o=sample(0,i*.1)
        assert recognizer.process_frame(i*.1,[(e,o)],stream_id="cam").events==()
    assert recognizer.finish("cam")==()


def test_motion_state_isolated_between_hands_and_disappearance():
    recognizer=TemporalHandMotionRecognizer()
    events=[]
    for i,x in enumerate([0,100,0,100,0]):
        a=sample(x/640,i*.1,track="hand-a",entity="entity-a")
        b=sample(0,i*.1,track="hand-b",entity="entity-b")
        events.extend(recognizer.process_frame(i*.1,[a,b],stream_id="cam").events)
    starts=[event for event in events if event.event_type==HandMotionEventType.WAVING_STARTED]
    assert len(starts)==1
    assert starts[0].tracking_id=="hand-a"

    b=sample(0,.5,track="hand-b",entity="entity-b")
    disappeared=recognizer.process_frame(.5,[b],stream_id="cam")
    assert len(disappeared.events)==1
    assert disappeared.events[0].event_type==HandMotionEventType.WAVING_INTERRUPTED
    assert disappeared.events[0].tracking_id=="hand-a"
    assert disappeared.events[0].reason_code.value=="HAND_DISAPPEARED"
    assert disappeared.results[0].state==HandMotionState.IDLE

    for i,x in enumerate([0,100,0,100,0],start=6):
        b=sample(x/640,i*.1,track="hand-b",entity="entity-b")
        result=recognizer.process_frame(i*.1,[b],stream_id="cam")
        events.extend(result.events)
    starts=[event for event in events if event.event_type==HandMotionEventType.WAVING_STARTED]
    assert [event.tracking_id for event in starts]==["hand-a","hand-b"]


def test_tracking_replacement_interrupts_and_starts_with_fresh_history():
    recognizer=TemporalHandMotionRecognizer()
    for t,x in ((0,0),(.1,100)):
        e,o=sample(x/640,t,track="old",entity="same-entity")
        recognizer.process_frame(t,[(e,o)],stream_id="cam")
    e,o=sample(0,.2,track="new",entity="same-entity")
    result=recognizer.process_frame(.2,[(e,o)],stream_id="cam")
    assert len(result.events)==1
    assert result.events[0].event_type==HandMotionEventType.WAVING_INTERRUPTED
    assert result.events[0].reason_code.value=="TRACKING_ID_CHANGED"
    assert result.events[0].candidate_start_timestamp==pytest.approx(.1)
    assert len(result.results)==1
    assert result.results[0].tracking_id=="new"
    assert result.results[0].direction_reversal_count==0
    assert set(recognizer._states)=={("cam","new")}


def test_unknown_and_gap_interrupt_and_clear_history():
    r, frames=run([0,100,0])
    e,o=sample(0, .3, valid=False)
    frame=r.process_frame(.3,[(e,o)],stream_id="cam")
    assert frame.results[0].state==HandMotionState.UNKNOWN
    assert len(frame.events)==1
    assert frame.events[0].reason_code.value=="UNKNOWN_LANDMARKS"
    assert frame.events[0].candidate_start_timestamp==pytest.approx(.1)
    assert not r._states


@pytest.mark.parametrize("interruption", ["unknown", "gap"])
def test_confirmed_wave_is_interrupted_without_becoming_ended(interruption):
    recognizer, frames=run([0,100,0,100,0])
    assert any(event.event_type==HandMotionEventType.WAVING_STARTED
               for frame in frames for event in frame.events)
    if interruption=="unknown":
        e,o=sample(0,.5,valid=False)
        reason="UNKNOWN_LANDMARKS"
        timestamp=.5
    else:
        e,o=sample(0,1.0)
        reason="LARGE_TIMESTAMP_GAP"
        timestamp=1.0
    result=recognizer.process_frame(timestamp,[(e,o)],stream_id="cam")
    assert len(result.events)==1
    event=result.events[0]
    assert event.event_type==HandMotionEventType.WAVING_INTERRUPTED
    assert event.reason_code.value==reason
    assert event.wave_start_timestamp==pytest.approx(.1)
    assert event.end_timestamp is None
    assert event.active_duration_seconds is None
    if interruption=="unknown":
        assert not recognizer._states
    else:
        assert result.results[0].state==HandMotionState.IDLE
        assert result.results[0].direction_reversal_count==0


def test_idle_lifecycle_does_not_emit_motion_interruption():
    r=TemporalHandMotionRecognizer()
    e,o=sample(0,0)
    r.process_frame(0,[(e,o)],stream_id="cam")
    assert r.process_frame(.1,[],stream_id="cam").events==()
    e,o=sample(0,.2)
    r.process_frame(.2,[(e,o)],stream_id="cam")
    assert r.finish("cam")==()
    e,o=sample(0,.3)
    r.process_frame(.3,[(e,o)],stream_id="cam")
    assert r.reset("cam")==()


def test_candidate_and_confirmed_motion_are_interrupted_with_identity():
    candidate, _=run([0,100])
    interrupted=candidate.finish("cam")
    assert len(interrupted)==1
    assert interrupted[0].event_type==HandMotionEventType.WAVING_INTERRUPTED
    assert interrupted[0].reason_code.value=="STREAM_TERMINATED"
    assert interrupted[0].candidate_start_timestamp==pytest.approx(.1)
    assert interrupted[0].wave_start_timestamp is None
    assert candidate.finish("cam")==()

    active, frames=run([0,100,0,100,0])
    assert any(event.event_type==HandMotionEventType.WAVING_STARTED
               for frame in frames for event in frame.events)
    interrupted=active.finish("cam")
    assert len(interrupted)==1
    assert interrupted[0].event_type==HandMotionEventType.WAVING_INTERRUPTED
    assert interrupted[0].wave_start_timestamp is not None
    assert active.finish("cam")==()


def test_dimensions_topology_and_timestamp_validation():
    e,o=sample(0,0)
    r=TemporalHandMotionRecognizer()
    assert r.process_frame(0,[(e,o)],stream_id="cam").results[0].state==HandMotionState.IDLE
    assert r.process_frame(0,[(e,o)],stream_id="cam").events==()
    bad=o.model_copy(update={"attributes":{**o.attributes,"image_dimensions":(0,480)}})
    assert r.process_frame(.1,[(e,bad)],stream_id="cam").results[0].state==HandMotionState.UNKNOWN


def test_config_rejects_unknown_and_inconsistent_values():
    with pytest.raises(ValueError): TemporalHandMotionConfig(extra_setting=True)
    with pytest.raises(ValueError): TemporalHandMotionConfig(inactivity_timeout_seconds=2,observation_window_seconds=1)


@pytest.mark.parametrize("update", [
    {"landmark_topology":"hand_22"},
    {"attributes":{"coordinate_space":"world","image_dimensions":(640,480),"handedness":"Left"}},
    {"attributes":{"coordinate_space":"normalized_image","image_dimensions":(0,480),"handedness":"Left"}},
    {"attributes":{"coordinate_space":"normalized_image","image_dimensions":(640,),"handedness":"Left"}},
])
def test_invalid_metadata_is_unknown(update):
    e,o=sample(0,0)
    o=o.model_copy(update=update)
    result=TemporalHandMotionRecognizer().process_frame(0,[(e,o)],stream_id="cam")
    assert result.results[0].state==HandMotionState.UNKNOWN


def test_invalid_and_low_quality_points_are_unknown():
    e,o=sample(0,0)
    points=list(o.landmarks)
    points[0]=points[0].model_copy(update={"confidence":0.01})
    result=TemporalHandMotionRecognizer().process_frame(0,[(e,o.model_copy(update={"landmarks":tuple(points)}))],stream_id="cam")
    assert result.results[0].state==HandMotionState.UNKNOWN
    points[0]=points[0].model_copy(update={"x":float("nan")})
    result=TemporalHandMotionRecognizer().process_frame(0,[(e,o.model_copy(update={"landmarks":tuple(points)}))],stream_id="cam")
    assert result.results[0].state==HandMotionState.UNKNOWN


def test_stream_and_tracking_histories_are_isolated_and_resettable():
    r=TemporalHandMotionRecognizer()
    e,o=sample(0,0,track="one")
    r.process_frame(0,[(e,o)],stream_id="cam-a")
    e2,o2=sample(0,0,track="one",entity="other")
    r.process_frame(0,[(e2,o2)],stream_id="cam-b")
    assert set(r._states)=={("cam-a","one"),("cam-b","one")}
    ended=r.reset_stream("cam-a")
    assert ended==()
    assert set(r._states)=={("cam-b","one")}


def test_public_stream_reset_dispatches_active_motion_interruption():
    manager=PerceptionManager()
    manager.enable_temporal_hand_motion_recognition()
    recognizer=manager._temporal_hand_motion_recognizer
    for i,x in enumerate([0,100,0,100,0]):
        e,o=sample(x/640,i*.1)
        recognizer.process_frame(i*.1,[(e,o)],stream_id="cam")

    class EngineStub:
        def __init__(self):
            self.perception_manager=manager
            self.dispatched=[]
        def dispatch_temporal_events(self, events):
            self.dispatched.extend(events)

    engine=EngineStub()
    vision=Vision(VisionConfig(rule=RuleDefinition(
        rule_id="hands",condition={"kind":"CONDITION","operator":"ENTITY_PRESENT","entity_type":"hand"})),
        engine,source=None,built_in_manager=False)
    vision.reset_stream("cam")
    assert len(engine.dispatched)==1
    assert engine.dispatched[0].event_type==HandMotionEventType.WAVING_INTERRUPTED
    assert engine.dispatched[0].reason_code.value=="EXPLICIT_RESET"
    assert manager.temporal_hand_motion_events==tuple(engine.dispatched)


def test_missing_hand_tracking_identity_drops_previous_history():
    r=TemporalHandMotionRecognizer()
    e,o=sample(0,0)
    r.process_frame(0,[(e,o)],stream_id="cam")
    lost=e.model_copy(update={"tracking_id":None})
    result=r.process_frame(.1,[(lost,o.model_copy(update={"timestamp":.1}))],stream_id="cam")
    assert result.results[0].state==HandMotionState.UNKNOWN
    assert result.events==()


def test_opt_in_capability_rule_and_jsonl_contracts():
    from universal_vision import TemporalHandMotionRecognizer as PublicRecognizer
    assert PublicRecognizer is TemporalHandMotionRecognizer
    assert VisionConfig(instruction="watch for hands").hand_temporal_motion is False
    rule=compile_rule(RuleDefinition(rule_id="wave",condition={"kind":"CONDITION","operator":"HAND_MOTION_IS",
        "entity_type":"hand","value":"WAVING","attribute":"LEFT"}))
    entity=Entity(entity_id="h",entity_type=EntityType.HAND,tracking_id="t")
    observation=Observation(entity_id="h",timestamp=1,source="synthetic",attributes={"temporal_hand_motion":{"events":[
        {"event_type":"WAVING_STARTED","handedness":"LEFT"}]}})
    scene=SceneState(frame_id="f",timestamp=1,entities=(entity,),observations=(observation,))
    assert RuleEvaluator().evaluate(rule,scene)[0].matched
    with pytest.raises(ValueError):
        RuleDefinition(rule_id="bad",condition={"kind":"CONDITION","operator":"HAND_MOTION_IS",
            "entity_type":"hand","value":"CLAPPING"})
    output=StringIO()
    logger=TemporalHandMotionJSONL(output)
    logger.record_scene(1,scene)
    assert '"record_type":"snapshot"' in output.getvalue()

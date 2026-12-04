import json
import threading

import numpy as np
import pytest

from universal_vision.ai.mock import MockLLMProvider
from universal_vision.core.engine import VisionEngine
from universal_vision.core.exceptions import EngineError
from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.scene.entities import EntityType
from universal_vision.scene.observations import BoundingBox


def _response():
    return json.dumps({
        "disposition": "ready",
        "rule": {"rule_id": "hands_visible", "condition": {
            "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"
        }},
        "required_entities": ["hand"], "required_modules": ["hands"],
        "requested_features": ["hands.entities"], "temporal_requirements": [],
    })


class MockHands:
    name = "mock_hands"

    def __init__(self):
        self.initialized = 0
        self.closed = 0
        self.calls = 0
        self.fail_next = False

    def initialize(self):
        self.initialized += 1

    def detect(self, frame):
        return None

    def process_frame(self, frame):
        self.calls += 1
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("temporary mock inference failure")
        return DetectionBatch((Detection(
            entity_type=EntityType.HAND, label="hand", confidence=0.95,
            bounding_box=BoundingBox(x_min=0.2, y_min=0.2, x_max=0.5, y_max=0.7),
            source=self.name,
        ),))

    def get_capabilities(self):
        return DetectorCapabilities(entity_types=frozenset({EntityType.HAND}),
                                    bounding_boxes=True, features=frozenset({"hands.entities"}))

    def close(self):
        self.closed += 1


class MockUnused:
    name = "mock_objects"

    def __init__(self):
        self.initialized = 0

    def initialize(self):
        self.initialized += 1

    def detect(self, frame):
        return None

    def process_frame(self, frame):
        return DetectionBatch()

    def get_capabilities(self):
        return DetectorCapabilities(entity_types=frozenset({EntityType.OBJECT}),
                                    features=frozenset({"objects.entities"}))

    def close(self):
        pass


def _frame(index):
    return Frame(np.zeros((12, 16, 3), dtype=np.uint8), f"frame-{index}", index / 10)


def test_end_to_end_compile_select_scene_evaluate_and_transition_dispatch():
    manager = PerceptionManager()
    hands, unused = MockHands(), MockUnused()
    manager.register(hands)
    manager.register(unused)
    delivered_one, delivered_two = [], []
    both_callbacks = threading.Event()
    engine = VisionEngine("Detect visible hands", perception_manager=manager,
                          provider=MockLLMProvider([_response()]))
    engine.register_callback("first", lambda event: (delivered_one.append(event), both_callbacks.set()))
    engine.register_callback("second", lambda event: (delivered_two.append(event), both_callbacks.set()))
    try:
        selected = engine.prepare()
        assert selected == ("mock_hands",)
        assert hands.initialized == 1
        assert unused.initialized == 0
        scene1, events1 = engine.process(_frame(1))
        scene2, events2 = engine.process(_frame(2))
        assert len(scene1.entities) == len(scene1.observations) == 1
        assert scene1.observations[0].confidence == 0.95
        assert len(scene2.entities) == 1
        assert len(events1) == 1
        assert events1[0].name == "hands_visible"
        assert events2 == ()  # condition remains true; rising event is dispatched once
        assert both_callbacks.wait(1.0)
        engine._callback_queue.join()
        assert [event.event_id for event in delivered_one] == [events1[0].event_id]
        assert [event.event_id for event in delivered_two] == [events1[0].event_id]
    finally:
        engine.close()
    assert hands.closed == 1


def test_stale_frames_are_rejected_before_inference():
    manager = PerceptionManager()
    hands = MockHands()
    manager.register(hands)
    engine = VisionEngine("Detect visible hands", perception_manager=manager,
                          provider=MockLLMProvider([_response()]))
    try:
        engine.process(_frame(2))
        with pytest.raises(EngineError, match="stale"):
            engine.process(_frame(1))
        assert hands.calls == 1
    finally:
        engine.close()


def test_run_reports_transient_inference_error_and_continues():
    class Frames:
        def __init__(self):
            self.frames = [_frame(1), _frame(2)]
            self.closed = False

        def initialize(self):
            pass

        def read(self):
            return self.frames.pop(0) if self.frames else None

        def close(self):
            self.closed = True

    manager = PerceptionManager()
    hands = MockHands()
    hands.fail_next = True
    manager.register(hands)
    reported = []
    source = Frames()
    engine = VisionEngine("Detect visible hands", perception_manager=manager,
                          provider=MockLLMProvider([_response()]), frame_source=source,
                          on_error=reported.append)
    try:
        assert engine.run() == 1
        assert len(reported) == 1
        assert "temporary mock inference failure" in str(reported[0])
        assert hands.calls == 2
    finally:
        engine.close()
    assert source.closed


def test_run_without_camera_source_is_explicit_error():
    engine = VisionEngine()
    with pytest.raises(EngineError, match="frame_source"):
        engine.run()
    engine.close()

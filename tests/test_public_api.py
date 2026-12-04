import json
import threading
from pathlib import Path

import numpy as np
import pytest

import universal_vision as uv
from universal_vision.ai.mock import MockLLMProvider
from universal_vision.core.exceptions import PerceptionError
from universal_vision.errors import (CameraUnavailableError, InvalidCallbackError,
                                     ClarificationRequiredError, InvalidConfigurationError, InvalidInstructionError,
                                     LocalLLMUnavailableError, MissingDetectorError,
                                     ModelUnavailableError, UnsupportedDetectionError,
                                     PreviewUnavailableError, VisionError)
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.scene.entities import EntityType
from universal_vision.scene.observations import BoundingBox


def response(rule_id="hand_present"):
    return json.dumps({
        "disposition": "ready",
        "rule": {"rule_id": rule_id, "condition": {
            "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"
        }},
        "required_entities": ["hand"], "required_modules": ["hands"],
        "requested_features": ["hands.entities"], "temporal_requirements": [],
    })


class HandsBackend:
    name = "api_hands"

    def __init__(self):
        self.initialized = False
        self.closed = False

    def initialize(self):
        self.initialized = True

    def detect(self, frame):
        return None

    def process_frame(self, frame):
        return DetectionBatch((Detection(EntityType.HAND, "hand", 0.9,
            BoundingBox(x_min=.2, y_min=.2, x_max=.5, y_max=.6), source=self.name),))

    def get_capabilities(self):
        return DetectorCapabilities(entity_types=frozenset({EntityType.HAND}),
                                    features=frozenset({"hands.entities"}))

    def close(self):
        self.closed = True


class MockCamera(uv.Camera):
    def __init__(self, camera_index=0, width=None, height=None, *, frames=None, fail=False):
        super().__init__(camera_index, width=width, height=height)
        self.frames = list(frames if frames is not None else [uv_frame(1)])
        self.fail = fail
        self.closed_for_test = False

    def initialize(self):
        if self.fail:
            raise PerceptionError("Could not open video source")

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def close(self):
        self.closed_for_test = True


def uv_frame(index):
    from universal_vision.perception.frames import Frame
    return Frame(np.zeros((10, 12, 3), dtype=np.uint8), f"api-{index}", index / 10)


def _manager(backend=None):
    manager = PerceptionManager()
    manager.register(backend or HandsBackend())
    return manager


def _api_source(monkeypatch, **kwargs):
    # Camera remains a public Camera instance while all hardware access is mocked.
    source = MockCamera(frames=kwargs.get("frames"), fail=kwargs.get("fail", False))
    monkeypatch.setattr(uv, "Camera", lambda *a, **k: source)
    return source


def test_create_compiles_natural_language_and_explain(monkeypatch):
    source = _api_source(monkeypatch)
    vision = uv.create("Detect visible hands", source=source, manager=_manager(),
                       provider=MockLLMProvider([response()]), config=None)
    explanation = vision.explain()
    assert "hand_present" in explanation
    assert "hands.entities" in explanation
    assert vision.config.input_kind == "camera"
    vision.stop()
    assert source.closed_for_test


def test_camera_video_image_sources_are_public_constructors(tmp_path):
    assert uv.Camera(2).camera_index == 2
    assert uv.Video(tmp_path / "clip.mp4").path == tmp_path / "clip.mp4"
    assert uv.Image(tmp_path / "still.png").path == tmp_path / "still.png"


def test_on_off_decorator_routing_and_start_stop(monkeypatch):
    source = _api_source(monkeypatch)
    vision = uv.create("Detect visible hands", source=source, manager=_manager(),
                       provider=MockLLMProvider([response()]))
    received, wrong_channel = [], []

    @vision.on("condition_detected")
    def callback(event):
        received.append(event.name)

    vision.on("another_event", lambda event: wrong_channel.append(event.name))

    assert vision.off("condition_detected", callback) is True
    vision.on("condition_detected", callback)
    assert vision.start() == 1
    assert received == ["hand_present"]
    assert wrong_channel == []
    assert source.closed_for_test
    vision.stop()  # idempotent after start's graceful cleanup
    with pytest.raises(VisionError, match="already stopped"):
        vision.start()


def test_callback_validation_and_off_all(monkeypatch):
    vision = uv.create("Detect visible hands", source=_api_source(monkeypatch), manager=_manager(),
                       provider=MockLLMProvider([response()]))
    with pytest.raises(InvalidCallbackError):
        vision.on("", lambda event: None)
    with pytest.raises(InvalidCallbackError):
        vision.on("ok", "not-callable")
    cb = lambda event: None
    vision.on("ok", cb)
    assert vision.off("ok")
    assert not vision.off("ok", cb)
    vision.stop()


def test_explicit_rule_configuration_skips_local_llm(monkeypatch):
    rule = {
        "rule_id": "explicit_hand", "event_name": "condition_detected",
        "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
    }
    source = _api_source(monkeypatch)
    vision = uv.create(rule=rule, source=source, manager=_manager())
    assert "explicit_hand" in vision.explain()
    assert vision.start() == 1


def test_configuration_save_and_load_roundtrip(tmp_path, monkeypatch):
    source = _api_source(monkeypatch)
    vision = uv.create("Detect visible hands", source=source, manager=None,
                       provider=MockLLMProvider([response()]))
    path = vision.save_config(tmp_path / "settings.json")
    loaded = vision.load_config(path, provider=MockLLMProvider([response()]))
    assert loaded.config.instruction == "Detect visible hands"
    assert loaded.config.input_kind == uv.VisionConfig.model_fields["input_kind"].default
    loaded.stop()
    vision.stop()


def test_invalid_configuration_and_file_errors_are_public(tmp_path):
    with pytest.raises(InvalidConfigurationError):
        uv.create(config={"instruction": "", "input_kind": "camera"})
    vision = uv.create("Detect visible hands", provider=MockLLMProvider([response()]))
    with pytest.raises(InvalidConfigurationError):
        vision.load_config(tmp_path / "missing.json")
    with pytest.raises(InvalidConfigurationError):
        vision.save_config(tmp_path)
    vision.stop()


def test_unsupported_instruction_has_public_error():
    with pytest.raises(UnsupportedDetectionError):
        uv.create("Detect a closed fist", provider=MockLLMProvider([]))


def test_ambiguous_instruction_exposes_clarification_question():
    with pytest.raises(ClarificationRequiredError) as exc:
        uv.create("Detect a car entering a region", provider=MockLLMProvider([]))
    assert "normalized image coordinates" in exc.value.question


def test_invalid_instruction_and_missing_local_model_errors(tmp_path):
    with pytest.raises(InvalidInstructionError):
        uv.create("Detect visible hands", provider=MockLLMProvider(["not json"]))
    with pytest.raises(ModelUnavailableError):
        uv.create(config={"instruction": "Detect visible hands", "llm_model_path": str(tmp_path / "absent.gguf")})


def test_local_server_unavailable_error(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"local test model marker")
    from universal_vision.ai.provider import LocalLLMProvider, LocalModelConfig
    class OfflineProvider(LocalLLMProvider):
        def check_connection(self):
            from universal_vision.ai.models import ConnectionStatus
            return ConnectionStatus(available=False, endpoint=self.endpoint, error="test offline")

        def generate_json(self, **kwargs):
            raise RuntimeError("test offline")

    provider = OfflineProvider(LocalModelConfig(model_path=model))
    with pytest.raises(LocalLLMUnavailableError):
        uv.create("Detect visible hands", provider=provider)


def test_camera_and_missing_detector_errors(monkeypatch):
    camera = _api_source(monkeypatch, fail=True)
    vision = uv.create("Detect visible hands", source=camera, manager=_manager(),
                       provider=MockLLMProvider([response()]))
    with pytest.raises(CameraUnavailableError):
        vision.start()
    assert camera.closed_for_test

    empty = PerceptionManager()
    rule = {"rule_id": "hand", "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT",
                                                 "entity_type": "hand"}}
    with pytest.raises(MissingDetectorError):
        uv.create(rule=rule, manager=empty)


def test_camera_disconnect_is_reported_and_source_is_released():
    class DisconnectingCamera(MockCamera):
        def read(self):
            if self.frames:
                return self.frames.pop(0)
            raise PerceptionError("Camera 0 failed to provide a frame")

    source = DisconnectingCamera()
    vision = uv.create("Detect visible hands", source=source, manager=_manager(),
                       provider=MockLLMProvider([response()]))
    with pytest.raises(CameraUnavailableError, match="Camera 0 failed"):
        vision.start()
    assert source.closed_for_test


def test_invalid_camera_index_is_rejected():
    rule = {"rule_id": "hand_present", "condition": {
        "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand",
    }}
    with pytest.raises(InvalidConfigurationError, match="camera_index"):
        uv.create(config={"rule": rule, "camera_index": -1})


def test_missing_local_hand_model_is_reported_and_source_is_released(tmp_path, monkeypatch):
    import importlib

    api_module = importlib.import_module("universal_vision.api")
    source = _api_source(monkeypatch)
    monkeypatch.setattr(api_module, "_make_source", lambda _config: source)
    vision = uv.create(config={
        "rule": {
            "rule_id": "hand_present",
            "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
        },
        "provider_backends": [{
            "provider": "mediapipe", "backend": "hands",
            "model_path": str(tmp_path / "missing-hand.task"),
        }],
    })
    with pytest.raises(ModelUnavailableError, match="missing-hand.task"):
        vision.start(max_frames=1)
    assert source.closed_for_test


def test_missing_video_path_is_reported_as_invalid_configuration(tmp_path):
    video_path = tmp_path / "missing.mp4"
    vision = uv.create(rule={
        "rule_id": "hand_present",
        "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
    }, source=uv.Video(video_path), manager=_manager())
    with pytest.raises(InvalidConfigurationError) as exc:
        vision.start(max_frames=1)
    assert str(video_path) in str(exc.value)


def test_invalid_provider_configuration_includes_validation_detail():
    with pytest.raises(InvalidConfigurationError, match="not_supported"):
        uv.create(config={
            "rule": {
                "rule_id": "object_present",
                "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "object"},
            },
            "provider_backends": [{
                "provider": "not_supported", "backend": "objects", "model_path": "local.pt",
            }],
        })


def test_corrupt_mediapipe_model_is_not_reported_as_missing_runtime(monkeypatch):
    class BrokenModelHandsBackend(HandsBackend):
        def initialize(self):
            raise PerceptionError("Could not load mediapipe_hand_landmarker model corrupt.task: invalid task")

    source = _api_source(monkeypatch)
    vision = uv.create(rule={
        "rule_id": "hand_present",
        "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
    }, source=source, manager=_manager(BrokenModelHandsBackend()))
    with pytest.raises(ModelUnavailableError, match="corrupt.task"):
        vision.start(max_frames=1)


def test_preview_uses_real_scene_boxes_and_quit_key(monkeypatch):
    source = _api_source(monkeypatch)
    calls = []

    class FakeCV:
        FONT_HERSHEY_SIMPLEX = 0
        INTER_AREA = 1
        INTER_LINEAR = 2
        COLOR_RGB2BGR = 3
        COLOR_GRAY2BGR = 4
        def rectangle(self, *args): calls.append("box")
        def circle(self, *args): calls.append("landmark")
        def line(self, *args): calls.append("connection")
        def putText(self, *args): calls.append("label")
        def resize(self, image, size, interpolation=None):
            return np.zeros((size[1], size[0], image.shape[2]), dtype=image.dtype)
        def cvtColor(self, image, code):
            return np.repeat(image[..., None], 3, axis=2) if image.ndim == 2 else image[..., ::-1].copy()
        def imshow(self, *args): calls.append("show")
        def waitKey(self, *args): return ord("q")
        def destroyWindow(self, *args): calls.append("destroy")

    monkeypatch.setitem(__import__("sys").modules, "cv2", FakeCV())
    vision = uv.create("Detect visible hands", source=source, manager=_manager(),
                       provider=MockLLMProvider([response()]))
    assert vision.preview() == 1
    assert {"box", "label", "show", "destroy"}.issubset(calls)
    assert source.closed_for_test


def test_preview_reports_gui_display_failure_and_releases_source(monkeypatch):
    source = _api_source(monkeypatch)

    class UnavailableGUI:
        INTER_AREA = 1
        INTER_LINEAR = 2
        FONT_HERSHEY_SIMPLEX = 0
        LINE_AA = 1
        def resize(self, image, size, interpolation=None):
            return np.zeros((size[1], size[0], image.shape[2]), dtype=image.dtype)
        def rectangle(self, *args): pass
        def circle(self, *args): pass
        def line(self, *args): pass
        def putText(self, *args): pass
        def imshow(self, *args): raise RuntimeError("GUI backend unavailable")
        def waitKey(self, *args): return 0
        def destroyWindow(self, *args): pass

    monkeypatch.setitem(__import__("sys").modules, "cv2", UnavailableGUI())
    vision = uv.create("Detect visible hands", source=source, manager=_manager(),
                       provider=MockLLMProvider([response()]))
    with pytest.raises(PreviewUnavailableError, match="preview"):
        vision.preview()
    assert source.closed_for_test


def test_preview_overlay_failure_does_not_turn_into_inference_failure(monkeypatch):
    source = _api_source(monkeypatch)
    calls = []

    class FailingOverlayCV:
        FONT_HERSHEY_SIMPLEX = 0
        INTER_AREA = 1
        INTER_LINEAR = 2
        COLOR_RGB2BGR = 3
        COLOR_GRAY2BGR = 4
        def rectangle(self, *args):
            raise RuntimeError("overlay paint failure")
        def resize(self, image, size, interpolation=None):
            return np.zeros((size[1], size[0], image.shape[2]), dtype=image.dtype)
        def imshow(self, *args):
            calls.append("shown")
        def waitKey(self, *args):
            return ord("q")
        def destroyWindow(self, *args):
            pass

    monkeypatch.setitem(__import__("sys").modules, "cv2", FailingOverlayCV())
    vision = uv.create("Detect visible hands", source=source, manager=_manager(),
                       provider=MockLLMProvider([response()]))
    assert vision.preview() == 1
    assert calls == ["shown"]
    assert len(vision._engine._latest_scene.entities) == 1


def test_config_gpu_selection_is_preserved():
    vision = uv.create(config={"instruction": "Detect visible hands", "delegate": "GPU", "debug": True},
                       provider=MockLLMProvider([response()]))
    assert vision.config.delegate == "GPU"
    assert "Debug mode: enabled" in vision.explain()
    vision.stop()


def test_default_mediapipe_configuration_registers_lazy_backends_without_loading_runtime():
    import subprocess
    import sys

    check_lazy_import = """
import sys
import universal_vision as uv
from universal_vision.api import _make_manager

assert "mediapipe" not in sys.modules
manager = _make_manager(uv.VisionConfig(instruction="Detect visible hands"))
try:
    assert len(manager.names()) == 4
    assert "mediapipe" not in sys.modules
    assert all(manager.get_capabilities(name).features for name in manager.names())
    assert manager.get("mediapipe_hand_landmarker").metadata["provider"] == "mediapipe"
finally:
    manager.close()
"""
    subprocess.run([sys.executable, "-c", check_lazy_import], check=True)


def test_closed_provider_config_rejects_unknown_fields(tmp_path):
    from pydantic import ValidationError
    from universal_vision.config import VisionConfig

    with pytest.raises(ValidationError):
        VisionConfig(instruction="Detect hands", provider_backends=[{
            "provider": "mediapipe", "backend": "hands", "model_path": tmp_path / "hand.task",
            "import_path": "some.module:Factory",
        }])


def test_static_gesture_rule_requires_explicit_public_api_opt_in():
    rule = {"rule_id": "peace", "condition": {"kind": "CONDITION", "operator": "GESTURE_IS",
            "entity_type": "hand", "value": "PEACE_SIGN"}}
    vision = uv.create(config={"rule": rule, "modules": ["hands"], "hand_static_gestures": True})
    assert "hands.static_gestures" in vision.explain()
    vision.stop()
    with pytest.raises(MissingDetectorError):
        uv.create(config={"rule": rule, "modules": ["hands"]})


def test_raised_hand_rule_requires_pose_recognition_opt_in():
    rule = {"rule_id": "left_raised", "condition": {"kind": "CONDITION",
            "operator": "RAISED_HAND_IS", "entity_type": "body", "value": "LEFT"}}
    vision = uv.create(config={"rule": rule, "modules": ["body"], "raised_hand_recognition": True})
    assert "body.raised_hands" in vision.explain()
    vision.stop()
    with pytest.raises(MissingDetectorError):
        uv.create(config={"rule": rule, "modules": ["body"]})


def test_temporal_hand_rule_requires_explicit_temporal_capability():
    rule = {"rule_id": "stable_peace", "condition": {"kind": "CONDITION",
            "operator": "HAND_GESTURE_STABLE", "entity_type": "hand", "value": "PEACE_SIGN"}}
    vision = uv.create(config={"rule": rule, "modules": ["hands"], "hand_temporal_gestures": True})
    assert "hands.temporal_gestures" in vision.explain()
    vision.stop()
    with pytest.raises(MissingDetectorError):
        uv.create(config={"rule": rule, "modules": ["hands"]})

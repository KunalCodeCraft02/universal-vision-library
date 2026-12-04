from __future__ import annotations

import builtins
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from universal_vision.config import UltralyticsBackendConfig, VisionConfig
from universal_vision.core.exceptions import PerceptionError
from universal_vision.perception.adapters.ultralytics_yolo import (
    UltralyticsYOLOBackend, ultralytics_capabilities,
)
from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.scene.entities import EntityType


class FakeModel:
    task = "detect"
    names = {0: "person", 1: "bicycle", 2: "car"}

    def __init__(self, result=None):
        self.result = result if result is not None else _result()
        self.calls = []
        self.predictor = None
        self.model = SimpleNamespace(cpu=lambda: self.calls.append(("cpu",)))

    def predict(self, image, **kwargs):
        self.calls.append(("predict", image, kwargs))
        return self.result

    def track(self, image, **kwargs):
        self.calls.append(("track", image, kwargs))
        return self.result


def _result(coords=None, classes=None, confidences=None, ids=None, names=None):
    coords = coords if coords is not None else [[.1, .2, .5, .8]]
    classes = classes if classes is not None else [0]
    confidences = confidences if confidences is not None else [.876]
    return [SimpleNamespace(
        boxes=SimpleNamespace(xyxyn=coords, cls=classes, conf=confidences, id=ids),
        names=names if names is not None else FakeModel.names,
    )]


def _config(path: Path, **updates) -> UltralyticsBackendConfig:
    return UltralyticsBackendConfig(provider="ultralytics", model_path=path, **updates)


def _frame(index=0, stream="stream-a"):
    return Frame(np.zeros((40, 60, 3), dtype=np.uint8), f"f{index}", index / 30,
                 source="test-camera", stream_id=stream)


def test_import_is_lazy_and_core_does_not_import_ultralytics():
    import universal_vision
    import universal_vision.perception.adapters.ultralytics_yolo

    assert universal_vision.__version__
    assert "ultralytics" not in __import__("sys").modules


def test_missing_optional_dependency_has_install_instructions(tmp_path, monkeypatch):
    model_path = tmp_path / "local.pt"
    model_path.touch()
    backend = UltralyticsYOLOBackend(_config(model_path))
    original_import = builtins.__import__

    def import_without_ultralytics(name, *args, **kwargs):
        if name == "ultralytics":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_ultralytics)
    with pytest.raises(PerceptionError, match="pip install.*yolo"):
        backend.initialize()


def test_missing_model_path_precedes_runtime_import_and_factory(tmp_path):
    called = []
    backend = UltralyticsYOLOBackend(_config(tmp_path / "missing.pt"),
                                     model_factory=lambda path: called.append(path))
    with pytest.raises(PerceptionError, match="model file not found"):
        backend.initialize()
    assert called == []


@pytest.mark.parametrize("configuration", [
    {"provider": "ultralytics", "backend": "objects", "model_path": "x.pt", "import_path": "pkg:X"},
    {"provider": "ultralytics", "backend": "objects", "model_path": "x.pt", "device": "gpu"},
    {"provider": "ultralytics", "backend": "objects", "model_path": "x.pt", "sha256": "bad"},
    {"provider": "ultralytics", "backend": "objects", "model_path": "x.pt", "class_filter": [1, 1]},
])
def test_configuration_rejects_unknown_and_invalid_values(configuration):
    with pytest.raises(ValidationError):
        UltralyticsBackendConfig.model_validate(configuration)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_fake_model_initialization_and_detection_normalization(tmp_path, device):
    path = tmp_path / "yolo26n.pt"
    path.touch()
    fake = FakeModel()
    built = []
    backend = UltralyticsYOLOBackend(_config(path, device=device),
                                     model_factory=lambda supplied: built.append(supplied) or fake)
    backend.initialize()
    batch = backend.process_frame(_frame())
    detection = batch.detections[0]
    assert built == [str(path)]
    assert detection.entity_type == EntityType.OBJECT
    assert detection.label == "person"
    assert detection.confidence == pytest.approx(.876)
    assert detection.bounding_box.model_dump() == {
        "x_min": .1, "y_min": .2, "x_max": .5, "y_max": .8,
    }
    assert detection.attributes["class_id"] == 0
    assert detection.attributes["provider"] == "ultralytics"
    assert detection.attributes["model_name"] == "yolo26n"
    assert fake.calls[0][0] == "predict"
    assert fake.calls[0][2]["device"] == device
    assert detection.tracking_id is None
    assert detection.tracking_policy == "none"
    assert "objects.tracking" not in backend.get_capabilities().features


def test_empty_results_and_class_filter_are_deterministic(tmp_path):
    path = tmp_path / "model.pt"
    path.touch()
    empty = FakeModel(result=[])
    backend = UltralyticsYOLOBackend(_config(path), model_factory=lambda _: empty)
    backend.initialize()
    assert backend.process_frame(_frame()).detections == ()
    backend.close()

    multi = FakeModel(result=_result(
        coords=[[.05, .1, .2, .3], [.3, .2, .9, .8]], classes=[1, 2],
        confidences=[.4, .95], names={1: "bicycle", 2: "car"},
    ))
    unfiltered = UltralyticsYOLOBackend(_config(path), model_factory=lambda _: multi)
    unfiltered.initialize()
    assert [item.label for item in unfiltered.process_frame(_frame()).detections] == ["bicycle", "car"]
    unfiltered.close()

    filtered = UltralyticsYOLOBackend(_config(path, class_filter=(2,)),
                                      model_factory=lambda _: multi)
    filtered.initialize()
    detections = filtered.process_frame(_frame()).detections
    assert [(d.label, d.attributes["class_id"], d.confidence) for d in detections] == [("car", 2, .95)]


def test_native_tracking_ids_are_preserved_and_missing_ids_stay_missing(tmp_path):
    path = tmp_path / "model.pt"
    path.touch()
    fake = FakeModel(result=_result(ids=[7]))
    backend = UltralyticsYOLOBackend(_config(path, tracking_enabled=True),
                                     model_factory=lambda _: fake)
    backend.initialize()
    detection = backend.process_frame(_frame()).detections[0]
    assert detection.tracking_id == "ultralytics:stream-a:0:7"
    assert detection.attributes["native_tracking_id"] == "7"
    assert detection.tracking_policy == "native"
    assert fake.calls[0][0] == "track"
    assert fake.calls[0][2]["persist"] is True
    assert "objects.tracking" in backend.get_capabilities().features
    backend.close()

    no_id = FakeModel(result=_result(ids=None))
    backend = UltralyticsYOLOBackend(_config(path, tracking_enabled=True),
                                     model_factory=lambda _: no_id)
    backend.initialize()
    manager = PerceptionManager()
    manager.register(backend)
    manager.enable(backend.name)
    scene = manager.process_frame(_frame())
    assert scene.entities[0].tracking_id is None
    manager.close()


def test_native_ids_persist_on_scene_entities_and_multiple_objects_remain_distinct(tmp_path):
    path = tmp_path / "model.pt"
    path.touch()
    fake = FakeModel(result=_result(
        coords=[[.1, .1, .3, .4], [.5, .2, .8, .9]],
        classes=[0, 2], confidences=[.9, .8], ids=[7, 12],
    ))
    backend = UltralyticsYOLOBackend(_config(path, tracking_enabled=True),
                                     model_factory=lambda _: fake)
    manager = PerceptionManager()
    manager.register(backend)
    manager.enable(backend.name)
    first_scene = manager.process_frame(_frame(0))
    second_scene = manager.process_frame(_frame(1))
    first_ids = [entity.tracking_id for entity in first_scene.entities]
    second_ids = [entity.tracking_id for entity in second_scene.entities]
    assert first_ids == ["ultralytics:stream-a:0:7", "ultralytics:stream-a:0:12"]
    assert second_ids == first_ids
    assert first_scene.entities[0].label == "person"
    assert first_scene.entities[1].label == "car"
    manager.close()


def test_tracking_frame_with_mixed_present_and_missing_native_ids(tmp_path):
    path = tmp_path / "model.pt"
    path.touch()
    fake = FakeModel(result=_result(
        coords=[[.1, .1, .3, .4], [.5, .2, .8, .9]],
        classes=[0, 2], confidences=[.9, .8], ids=[7, None],
    ))
    backend = UltralyticsYOLOBackend(_config(path, tracking_enabled=True),
                                     model_factory=lambda _: fake)
    backend.initialize()
    detections = backend.process_frame(_frame()).detections
    assert [item.tracking_id for item in detections] == ["ultralytics:stream-a:0:7", None]
    assert detections[1].attributes.get("native_tracking_id") is None
    backend.close()


def test_tracker_model_state_isolated_and_reset_per_stream(tmp_path):
    path = tmp_path / "model.pt"
    path.touch()
    built = []

    def create(_):
        model = FakeModel(result=_result(ids=[1]))
        built.append(model)
        return model

    backend = UltralyticsYOLOBackend(_config(path, tracking_enabled=True), model_factory=create)
    backend.initialize()
    first = backend.process_frame(_frame(0, "camera-1")).detections[0]
    next_first = backend.process_frame(_frame(1, "camera-1")).detections[0]
    second = backend.process_frame(_frame(1, "camera-2")).detections[0]
    assert len(built) == 2
    assert first.tracking_id == "ultralytics:camera-1:0:1"
    assert next_first.tracking_id == first.tracking_id
    assert second.tracking_id == "ultralytics:camera-2:0:1"
    assert [call[0] for call in built[0].calls if call[0] == "track"] == ["track", "track"]
    assert built[1].calls[-1][0] == "track"
    backend.reset_stream("camera-1")
    reset = backend.process_frame(_frame(2, "camera-1")).detections[0]
    assert len(built) == 3
    assert reset.tracking_id == "ultralytics:camera-1:1:1"
    backend.close()
    backend.close()
    assert len([call for model in built for call in model.calls if call[0] == "cpu"]) == 3


def test_manager_does_not_replace_provider_identity_with_iou_identity(tmp_path):
    path = tmp_path / "model.pt"
    path.touch()
    backend = UltralyticsYOLOBackend(_config(path, tracking_enabled=True),
                                     model_factory=lambda _: FakeModel(result=_result(ids=[9])))
    manager = PerceptionManager()
    manager.register(backend)
    manager.enable(backend.name)
    scene = manager.process_frame(_frame())
    assert scene.entities[0].tracking_id == "ultralytics:stream-a:0:9"
    manager.reset_stream("stream-a")
    manager.close()


def test_explicit_api_provider_selection_registers_only_yolo_objects(tmp_path, monkeypatch):
    import universal_vision.perception.adapters.ultralytics_yolo as adapter_module
    from universal_vision.api import _make_manager

    path = tmp_path / "model.pt"
    path.touch()
    config = VisionConfig(instruction="Detect objects", provider_backends=[{
        "provider": "ultralytics", "backend": "objects", "model_path": path,
    }])

    class SelectedBackend(UltralyticsYOLOBackend):
        def __init__(self, configuration):
            super().__init__(configuration, model_factory=lambda _: FakeModel())

    monkeypatch.setattr(adapter_module, "UltralyticsYOLOBackend", SelectedBackend)
    manager = _make_manager(config)
    assert manager.names() == ("ultralytics_yolo_object_detector",)
    assert manager.get_capabilities(manager.names()[0]).features == ultralytics_capabilities(
        config.provider_backends[0]
    ).features
    assert manager.configure_for_features({"objects.entities"}) == ("ultralytics_yolo_object_detector",)
    manager.close()


def test_optional_real_model_smoke():
    model_value = os.environ.get("UVL_YOLO_MODEL")
    if not model_value or not Path(model_value).is_file():
        pytest.skip("set UVL_YOLO_MODEL to a locally supplied YOLO26n .pt checkpoint")
    if importlib.util.find_spec("ultralytics") is None:
        pytest.skip("install the optional yolo extra in the integration environment")
    path = Path(model_value)
    config = _config(path)
    backend = UltralyticsYOLOBackend(config)
    backend.initialize()
    try:
        frame = Frame(np.zeros((640, 640, 3), dtype=np.uint8), "synthetic-smoke", 0.0,
                      source="integration", stream_id="integration")
        assert backend.process_frame(frame).detections is not None
    finally:
        backend.close()

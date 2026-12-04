from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np
import pytest

from universal_vision.core.exceptions import PerceptionError
from universal_vision.perception.adapters.mediapipe_holistic import MediaPipeHolisticBackend
from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.scene.entities import EntityType


def frame(index: int, timestamp: float | None = None, color="RGB"):
    return Frame(np.zeros((64, 80, 3), dtype=np.uint8), f"h{index}",
                 index / 30 if timestamp is None else timestamp, color_space=color)


def points(count, *, x_offset=0.1, y_offset=0.1):
    return [SimpleNamespace(x=x_offset + (i % 3) * .1, y=y_offset + (i // 3) * .01,
                            z=-.2, visibility=.9, presence=.8) for i in range(count)]


def result(*, face=None, pose=None, left=None, right=None, blendshapes=None):
    return SimpleNamespace(face_landmarks=face or (), pose_landmarks=pose or (),
                           left_hand_landmarks=left or (), right_hand_landmarks=right or (),
                           face_blendshapes=blendshapes)


def test_adapter_import_does_not_require_mediapipe():
    code = "import sys; sys.modules['mediapipe'] = None; from universal_vision.perception.adapters.mediapipe_holistic import MediaPipeHolisticBackend"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_bundle_is_rejected_before_runtime_import(tmp_path, monkeypatch):
    backend = MediaPipeHolisticBackend(tmp_path / "missing.task")
    monkeypatch.setitem(sys.modules, "mediapipe", None)
    with pytest.raises(PerceptionError, match="model bundle file not found"):
        backend.initialize()


def test_missing_required_holistic_api_is_reported_without_auto_upgrade(tmp_path, monkeypatch):
    model = tmp_path / "holistic.task"
    model.write_bytes(b"fixture")
    monkeypatch.setitem(sys.modules, "mediapipe", SimpleNamespace(tasks=SimpleNamespace(vision=SimpleNamespace())))
    with pytest.raises(PerceptionError, match="HolisticLandmarker.*HolisticLandmarkerOptions.*RunningMode"):
        MediaPipeHolisticBackend(model).initialize()


def _fake_mediapipe(monkeypatch, fake_task):
    class BaseOptions:
        class Delegate:
            CPU = "CPU"
            GPU = "GPU"

        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Options:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Landmarker:
        @staticmethod
        def create_from_options(options):
            fake_task.options = options
            return fake_task

    fake_mp = SimpleNamespace(
        tasks=SimpleNamespace(BaseOptions=BaseOptions,
                              vision=SimpleNamespace(HolisticLandmarker=Landmarker,
                                                     HolisticLandmarkerOptions=Options,
                                                     RunningMode=SimpleNamespace(VIDEO="VIDEO"))),
        ImageFormat=SimpleNamespace(SRGB="SRGB"),
        Image=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    return fake_mp


def test_initialization_video_options_timestamps_and_idempotent_close(tmp_path, monkeypatch):
    model = tmp_path / "holistic.task"
    model.write_bytes(b"fixture")

    class Task:
        options = None
        closed = 0
        calls = []

        def detect_for_video(self, image, timestamp):
            self.calls.append((image, timestamp))
            return result()

        def close(self):
            self.closed += 1

    task = Task()
    _fake_mediapipe(monkeypatch, task)
    backend = MediaPipeHolisticBackend(model)
    backend.initialize()
    backend.initialize()
    assert task.options.kwargs["running_mode"] == "VIDEO"
    assert backend.process_frame(frame(1, timestamp=.101, color="BGR")).detections == ()
    with pytest.raises(PerceptionError, match="timestamps must increase strictly"):
        backend.process_frame(frame(2, timestamp=.1014))  # rounds to the same millisecond
    backend.close()
    backend.close()
    assert task.closed == 1


def test_landmark_conversion_preserves_four_outputs_and_handedness():
    backend = MediaPipeHolisticBackend("unused.task", output_face_blendshapes=True)
    categories = [SimpleNamespace(category_name="jawOpen", score=.73)]
    batch = backend._convert_result(result(face=points(478), pose=points(33),
                                           left=points(21, x_offset=.1),
                                           right=points(21, x_offset=.6), blendshapes=categories))
    assert [item.entity_type for item in batch.detections] == [
        EntityType.BODY, EntityType.FACE, EntityType.HAND, EntityType.HAND,
    ]
    body, face, left, right = batch.detections
    assert len(body.landmarks) == 33 and body.attributes["z_reference"] == "midpoint_of_hips"
    assert body.attributes["coordinate_space"] == "normalized_image"
    assert body.landmark_topology == "pose_33"
    assert body.landmarks[15].name == "left_wrist"
    assert len(face.landmarks) == 478
    assert face.attributes["blendshapes"] == {"jawOpen": .73}
    assert left.label == "left" and left.attributes["handedness"] == "left"
    assert right.label == "right" and right.attributes["handedness"] == "right"
    assert all(0 <= item.x <= 1 and 0 <= item.y <= 1 for item in face.landmarks)
    assert face.landmarks[0].z == -.2
    assert all(detection.bounding_box is not None for detection in batch.detections)


def test_empty_and_partial_outputs_do_not_create_false_entities():
    backend = MediaPipeHolisticBackend("unused.task")
    assert backend._convert_result(result()).detections == ()
    partial = backend._convert_result(result(pose=points(33), left=points(21)))
    assert [item.entity_type for item in partial.detections] == [EntityType.BODY, EntityType.HAND]


def test_capabilities_are_limited_to_emitted_holistic_features():
    caps = MediaPipeHolisticBackend("unused.task").get_capabilities()
    assert caps.max_entities == 4  # body, face, left hand, right hand
    assert caps.entity_types == frozenset({EntityType.BODY, EntityType.FACE, EntityType.HAND})
    assert "objects.entities" not in caps.features
    assert "hands.handedness" in caps.features
    assert "face.blendshapes" not in caps.features
    assert "face.blendshapes" in MediaPipeHolisticBackend(
        "unused.task", output_face_blendshapes=True).get_capabilities().features


def test_combined_backend_wins_minimal_selection_against_three_individual_backends(tmp_path, monkeypatch):
    from universal_vision.config import MediaPipeBackendConfig, VisionConfig
    from universal_vision.api import _make_manager
    monkeypatch.setattr(MediaPipeHolisticBackend, "initialize", lambda self: None)

    names = ("hands", "face", "body", "holistic")
    provider_backends = tuple(MediaPipeBackendConfig(
        backend=name, model_path=tmp_path / f"{name}.task") for name in names)
    config = VisionConfig(instruction="Detect visible hands", provider_backends=provider_backends)
    manager = _make_manager(config)
    selected = manager.configure_for_features(("hands.entities", "face.entities", "body.entities"))
    assert selected == ("mediapipe_holistic",)
    manager.close()


def test_public_api_accepts_explicit_holistic_provider_config(tmp_path, monkeypatch):
    from universal_vision.api import _make_manager
    from universal_vision.config import MediaPipeBackendConfig, VisionConfig
    import universal_vision as uv

    monkeypatch.setattr(MediaPipeHolisticBackend, "initialize", lambda self: None)
    settings = VisionConfig(rule={
        "rule_id": "hand_seen",
        "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
    }, provider_backends=(MediaPipeBackendConfig(
        backend="holistic", model_path=tmp_path / "holistic.task"),))
    manager = _make_manager(settings)
    vision = uv.create(config=settings, manager=manager)
    manager.configure_for_features(("hands.entities",))
    assert manager.enabled_names == ("mediapipe_holistic",)
    vision.stop()


@pytest.mark.integration
def test_real_holistic_model_smoke(monkeypatch):
    path = os.environ.get("UVL_HOLISTIC_MODEL")
    if not path or not Path(path).is_file():
        pytest.skip("Set UVL_HOLISTIC_MODEL to an explicitly downloaded Holistic bundle")
    pytest.importorskip("mediapipe")
    backend = MediaPipeHolisticBackend(path)
    try:
        backend.initialize()
        output = backend.process_frame(frame(1, timestamp=1.0))
        assert isinstance(output.detections, tuple)
    finally:
        backend.close()

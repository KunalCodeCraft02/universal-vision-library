from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from universal_vision.core.exceptions import ConfigurationError, PerceptionError, UnsupportedInstructionError
from universal_vision.perception.frames import Frame
from universal_vision.perception.identity import EntityIdManager, TrackingIdentityAssociator
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.perception.preprocessing import FramePreprocessor
from universal_vision.perception.sources import ImageSource, OpenCVCameraSource, VideoFileSource
from universal_vision.perception.adapters.mediapipe_tasks import (
    MediaPipeFaceLandmarker, MediaPipeHandLandmarker, MediaPipeObjectDetector, MediaPipePoseLandmarker,
)
from universal_vision.scene.entities import EntityType
from universal_vision.scene.observations import BoundingBox


class MockDetector:
    def __init__(self, name: str, detections=(), error: Exception | None = None):
        self.name = name
        self.detections = tuple(detections)
        self.error = error
        self.initialized = 0
        self.closed = 0
        self.processed = []

    def initialize(self):
        self.initialized += 1

    def detect(self, frame):
        return self.detections

    def process_frame(self, frame):
        self.processed.append(frame.frame_id)
        if self.error:
            raise self.error
        return DetectionBatch(self.detections)

    def get_capabilities(self):
        return DetectorCapabilities(entity_types=frozenset({EntityType.OBJECT}), bounding_boxes=True)

    def close(self):
        self.closed += 1


def frame(index: int, timestamp: float | None = None, color: str = "RGB") -> Frame:
    return Frame(np.zeros((16, 24, 3), dtype=np.uint8), f"f{index}", index / 30 if timestamp is None else timestamp,
                 color_space=color, source="test")


def detection(label: str, x: float = .1, confidence: float | None = .8) -> Detection:
    return Detection(EntityType.OBJECT, label, confidence,
                     BoundingBox(x_min=x, y_min=.1, x_max=x + .2, y_max=.4), source="mock")


def test_manager_runs_only_explicitly_enabled_detector_and_closes() -> None:
    manager = PerceptionManager()
    active = MockDetector("active", [detection("cup")])
    dormant = MockDetector("dormant", [detection("book")])
    manager.register(active)
    manager.register(dormant)
    manager.enable("active")
    output = manager.process_frame(frame(1))
    assert active.initialized == 1 and active.processed == ["f1"]
    assert dormant.initialized == 0 and dormant.processed == []
    assert [entity.label for entity in output.entities] == ["cup"]
    manager.close()
    assert active.closed == 1


def test_multiple_modules_share_frame_and_entity_ids_are_unique() -> None:
    manager = PerceptionManager()
    hand = MockDetector("hand", [Detection(EntityType.HAND, "left", .9, source="hand")])
    objects = MockDetector("object", [detection("cup")])
    manager.register(hand)
    manager.register(objects)
    manager.enable("hand")
    manager.enable("object")
    current = frame(2, timestamp=5.0)
    scene = manager.process_frame(current)
    assert hand.processed == objects.processed == [current.frame_id]
    assert len(scene.entities) == 2
    assert len({entity.entity_id for entity in scene.entities}) == 2
    assert {obs.timestamp for obs in scene.observations} == {5.0}


def test_empty_detector_results_remain_empty() -> None:
    manager = PerceptionManager()
    manager.register(MockDetector("empty"))
    manager.enable("empty")
    scene = manager.process_frame(frame(1))
    assert scene.entities == () and scene.observations == ()


def test_landmark_topology_survives_scene_standardization():
    manager = PerceptionManager()
    item = Detection(EntityType.HAND, "left", .9, landmarks=(), source="fake",
                     landmark_topology="hand_21")
    manager.register(MockDetector("topology", (item,)))
    manager.enable("topology")
    scene = manager.process_frame(frame(1))
    assert scene.observations[0].landmark_topology == "hand_21"


def test_lazy_factory_selects_declared_capabilities_and_closes_idempotently() -> None:
    manager = PerceptionManager()
    single = MockDetector("fake_hand")
    combined = MockDetector("fake_combo")
    hand_caps = DetectorCapabilities(entity_types=frozenset({EntityType.HAND}),
                                     features=frozenset({"hands.entities"}))
    combo_caps = DetectorCapabilities(entity_types=frozenset({EntityType.HAND, EntityType.FACE}),
                                      features=frozenset({"hands.entities", "face.entities"}))
    class DeclaredFake(MockDetector):
        def __init__(self, name, capabilities):
            super().__init__(name)
            self.capabilities = capabilities

        def get_capabilities(self):
            return self.capabilities

    single = DeclaredFake("fake_hand", hand_caps)
    combined = DeclaredFake("fake_combo", combo_caps)
    builds = []
    manager.register_factory("fake_hand", lambda: (builds.append("hand") or single),
                             provider="fake_a", capabilities=hand_caps)
    manager.register_factory("fake_combo", lambda: (builds.append("combo") or combined),
                             provider="fake_b", capabilities=combo_caps)
    assert builds == []
    assert manager.configure_for_features(("hands.entities", "face.entities")) == ("fake_combo",)
    assert builds == ["combo"] and single.initialized == 0 and combined.initialized == 1
    manager.close()
    manager.close()
    assert combined.closed == 1


def test_lazy_factory_rejects_unavailable_features_without_initializing() -> None:
    manager = PerceptionManager()
    builds = []
    caps = DetectorCapabilities(entity_types=frozenset({EntityType.HAND}),
                                features=frozenset({"hands.entities"}))
    manager.register_factory("hand", lambda: builds.append(True), provider="fake", capabilities=caps)
    with pytest.raises(UnsupportedInstructionError, match="No registered perception backend provides"):
        manager.configure_for_features(("face.entities",))
    assert builds == []


def test_factory_validates_closed_provider_configuration_before_initialization():
    from pydantic import BaseModel, ConfigDict
    from universal_vision.core.exceptions import ConfigurationError

    class FakeConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")
        threshold: float

    caps = DetectorCapabilities(entity_types=frozenset({EntityType.HAND}),
                                features=frozenset({"hands.entities"}))
    manager = PerceptionManager()
    class ConfiguredDetector(MockDetector):
        def get_capabilities(self):
            return caps

    configured = ConfiguredDetector("configured")
    received = []
    manager.register_factory("configured", lambda config: (received.append(config) or configured),
                             provider="typed_fake", capabilities=caps, config_model=FakeConfig,
                             configuration={"threshold": 0.4})
    assert received == []
    manager.configure_for_features(("hands.entities",))
    assert received[0].threshold == 0.4
    manager.close()
    with pytest.raises(ConfigurationError):
        PerceptionManager().register_factory("bad", lambda: configured, provider="typed_fake",
            capabilities=caps, config_model=FakeConfig, configuration={"threshold": .5, "eval": "x"})


def test_public_import_does_not_load_mediapipe_or_native_runtime():
    import subprocess
    import sys

    code = "import sys, universal_vision; assert 'mediapipe' not in sys.modules; assert 'cv2' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_manager_requires_enabled_detector_and_propagates_backend_errors() -> None:
    manager = PerceptionManager()
    with pytest.raises(ConfigurationError):
        manager.process_frame(frame(1))
    failing = MockDetector("failure", error=RuntimeError("backend failure"))
    manager.register(failing)
    manager.enable("failure")
    with pytest.raises(PerceptionError, match="backend failure"):
        manager.process_frame(frame(1))


def test_manager_rejects_non_monotonic_frame_timestamps() -> None:
    manager = PerceptionManager()
    manager.register(MockDetector("mock"))
    manager.enable("mock")
    manager.process_frame(frame(1, timestamp=1.0))
    with pytest.raises(PerceptionError, match="timestamps must increase strictly"):
        manager.process_frame(frame(2, timestamp=1.0))


def test_tracking_id_association_and_entity_id_uniqueness() -> None:
    associator = TrackingIdentityAssociator(minimum_iou=.2)
    first = associator.assign((detection("person", .1), detection("person", .6)))
    second = associator.assign((detection("person", .61), detection("person", .11)))
    assert second == (first[1], first[0])
    ids = EntityIdManager()
    assert ids.create("detector", "f") != ids.create("detector", "f")


def test_preprocessor_converts_bgr_to_rgb_without_requiring_cv2() -> None:
    bgr = np.array([[[1, 2, 3]]], dtype=np.uint8)
    converted = FramePreprocessor().process(Frame(bgr, "color", 0, color_space="BGR"))
    assert converted.color_space == "RGB"
    assert converted.image.tolist() == [[[3, 2, 1]]]


def test_mediapipe_adapter_advances_distinct_timestamps_that_round_to_same_ms() -> None:
    timestamps = []

    class FakeMediaPipe:
        ImageFormat = SimpleNamespace(SRGB="SRGB")

        @staticmethod
        def Image(*, image_format, data):
            return SimpleNamespace(image_format=image_format, data=data)

    class FakeTask:
        def detect_for_video(self, _image, timestamp_ms):
            timestamps.append(timestamp_ms)
            return SimpleNamespace()

        def close(self):
            pass

    detector = MediaPipeHandLandmarker("unused.task")
    detector._mp = FakeMediaPipe()
    detector._task = FakeTask()

    detector.detect(frame(1, timestamp=1.0001, color="BGR"))
    detector.detect(frame(2, timestamp=1.0002, color="BGR"))

    assert timestamps == [1000, 1001]
    with pytest.raises(PerceptionError, match="Frame timestamps must increase strictly"):
        detector.detect(frame(3, timestamp=1.0002, color="BGR"))


def test_camera_video_and_image_sources_handle_reads(tmp_path: Path, monkeypatch) -> None:
    import universal_vision.perception.sources as sources

    class FakeCapture:
        def __init__(self, value):
            self.value = value
            self.released = False

        def isOpened(self):
            return True

        def set(self, *_args):
            return True

        def get(self, prop):
            return 30.0 if prop == 5 else 0.0

        def read(self):
            return False, None

        def release(self):
            self.released = True

    class FakeCv2:
        CAP_PROP_FRAME_WIDTH = 3
        CAP_PROP_FRAME_HEIGHT = 4
        CAP_PROP_FPS = 5
        CAP_PROP_POS_MSEC = 6
        IMREAD_COLOR = 1

        def __init__(self):
            self.captures = []

        def VideoCapture(self, source):
            capture = FakeCapture(source)
            self.captures.append(capture)
            return capture

        def imread(self, _path, _flag):
            return np.ones((3, 4, 3), dtype=np.uint8)

    fake_cv = FakeCv2()
    monkeypatch.setattr(sources, "_opencv", lambda: fake_cv)
    camera = OpenCVCameraSource(1, width=640, height=480)
    camera.initialize()
    with pytest.raises(PerceptionError, match="Camera 1 failed"):
        camera.read()
    camera.close()
    assert fake_cv.captures[0].released

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"file fixture")
    video = VideoFileSource(video_path)
    video.initialize()
    assert video.read() is None
    video.close()

    image = ImageSource(tmp_path / "still.jpg")
    image.initialize()
    loaded = image.read()
    assert loaded is not None and loaded.width == 4 and loaded.height == 3
    assert image.read() is None


def test_camera_source_open_failure_releases_capture(monkeypatch) -> None:
    import universal_vision.perception.sources as sources

    class ClosedCapture:
        released = False

        def isOpened(self):
            return False

        def release(self):
            self.released = True

    class FakeCv2:
        def __init__(self):
            self.capture = ClosedCapture()

        def VideoCapture(self, _source):
            return self.capture

    fake_cv = FakeCv2()
    monkeypatch.setattr(sources, "_opencv", lambda: fake_cv)
    camera = OpenCVCameraSource(99)
    with pytest.raises(PerceptionError, match="Could not open video source"):
        camera.initialize()
    assert fake_cv.capture.released


def test_media_pipe_task_model_errors_are_clear(tmp_path: Path) -> None:
    missing = tmp_path / "missing.task"
    detector = MediaPipeHandLandmarker(missing)
    with pytest.raises(PerceptionError, match="model file not found"):
        detector.initialize()


def test_mediapipe_converters_normalize_multiple_people_hands_faces_and_objects(tmp_path: Path) -> None:
    hand = MediaPipeHandLandmarker(tmp_path / "unused")
    points = [SimpleNamespace(x=.1 + i * .01, y=.2 + i * .01, z=0.0,
                              visibility=.73 if i == 0 else None,
                              presence=.84 if i == 0 else None) for i in range(21)]
    hand_result = SimpleNamespace(hand_landmarks=[points, points], handedness=[
        [SimpleNamespace(category_name="Left", score=.91)],
        [SimpleNamespace(category_name="Right", score=.88)],
    ])
    hands = hand._convert_result(hand_result, frame(0))
    assert len(hands.detections) == 2
    assert hands.detections[0].landmarks[0].name == "wrist"
    assert hands.detections[0].landmarks[0].visibility == .73
    assert hands.detections[0].landmarks[0].presence == .84
    assert hands.detections[0].confidence is None
    assert hands.detections[0].attributes["handedness_confidence"] == .91

    face = MediaPipeFaceLandmarker(tmp_path / "unused")
    face_result = SimpleNamespace(face_landmarks=[points, points], face_blendshapes=[])
    faces = face._convert_result(face_result, frame(0))
    assert len(faces.detections) == 2
    assert faces.detections[0].confidence is None
    assert faces.detections[0].landmarks[0].confidence is None

    pose = MediaPipePoseLandmarker(tmp_path / "unused")
    pose_points = [SimpleNamespace(x=.1 + i * .01, y=.2 + i * .01, z=0.0,
                                   visibility=.75, presence=.8) for i in range(33)]
    poses = pose._convert_result(SimpleNamespace(pose_landmarks=[pose_points, pose_points]), frame(0))
    assert len(poses.detections) == 2
    assert poses.detections[0].landmarks[0].name == "nose"
    assert poses.detections[0].confidence is None
    assert poses.detections[0].attributes["mean_landmark_visibility"] == .75
    assert poses.detections[0].attributes["coordinate_space"] == "normalized_image"
    assert poses.detections[0].landmark_topology == "pose_33"
    assert poses.detections[0].landmarks[15].name == "left_wrist"

    objects = MediaPipeObjectDetector(tmp_path / "unused")
    object_result = SimpleNamespace(detections=[
        SimpleNamespace(bounding_box=SimpleNamespace(origin_x=2, origin_y=3, width=6, height=5),
                        categories=[SimpleNamespace(category_name="cup", score=.86, index=3)]),
        SimpleNamespace(bounding_box=SimpleNamespace(origin_x=12, origin_y=3, width=6, height=5),
                        categories=[SimpleNamespace(category_name="book", score=.78, index=4)]),
    ])
    found = objects._convert_result(object_result, frame(0))
    assert len(found.detections) == 2
    assert found.detections[0].bounding_box.x_min == pytest.approx(2 / 24)


@pytest.mark.integration
@pytest.mark.parametrize(("env_name", "adapter"), [
    ("UVL_HAND_MODEL", MediaPipeHandLandmarker),
    ("UVL_FACE_MODEL", MediaPipeFaceLandmarker),
    ("UVL_POSE_MODEL", MediaPipePoseLandmarker),
    ("UVL_OBJECT_MODEL", MediaPipeObjectDetector),
])
def test_real_mediapipe_model_smoke(env_name, adapter, monkeypatch):
    import os
    path = os.environ.get(env_name)
    if not path or not Path(path).is_file():
        pytest.skip(f"Set {env_name} to a downloaded MediaPipe model asset")
    pytest.importorskip("mediapipe")
    detector = adapter(path)
    try:
        detector.initialize()
        output = detector.process_frame(frame(0, timestamp=1.0))
        assert isinstance(output, DetectionBatch)
    finally:
        detector.close()

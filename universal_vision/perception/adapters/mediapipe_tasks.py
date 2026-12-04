"""Lazy MediaPipe Tasks adapters. Model assets and MediaPipe are user-provided."""

from abc import ABC, abstractmethod
from pathlib import Path

from universal_vision.core.exceptions import PerceptionError
from universal_vision.perception.frames import Frame
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.perception.preprocessing import FramePreprocessor
from universal_vision.scene.entities import EntityType
from universal_vision.scene.observations import BoundingBox, Landmark


_POSE_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)


def _video_timestamp_ms(timestamp_seconds: float, previous_timestamp_ms: int) -> int:
    return max(round(timestamp_seconds * 1000), previous_timestamp_ms + 1)


class _MediaPipeTaskDetector(ABC):
    task_name: str
    entity_type: EntityType

    def __init__(self, model_path: str | Path, *, max_entities: int = 4,
                 confidence_threshold: float = 0.5, delegate: str = "CPU") -> None:
        if max_entities < 1:
            raise ValueError("max_entities must be positive")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be within [0, 1]")
        if delegate not in {"CPU", "GPU"}:
            raise ValueError("delegate must be CPU or GPU")
        self.model_path = Path(model_path)
        self.max_entities = max_entities
        self.confidence_threshold = confidence_threshold
        self.delegate = delegate
        self._mp = None
        self._task = None
        self._last_timestamp_ms = -1
        self._last_timestamp_seconds: float | None = None
        self._preprocessor = FramePreprocessor(output_color_space="RGB")

    @property
    def name(self) -> str:
        return self.task_name

    def initialize(self) -> None:
        if self._task is not None:
            return
        if not self.model_path.is_file():
            raise PerceptionError(f"{self.task_name} model file not found: {self.model_path}")
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise PerceptionError("MediaPipe Tasks adapters require the optional 'mediapipe' dependency") from exc
        try:
            self._mp = mp
            self._task = self._create_task(mp, self.model_path)
        except Exception as exc:
            self._mp = None
            self._task = None
            raise PerceptionError(f"Could not load {self.task_name} model {self.model_path}: {exc}") from exc

    @abstractmethod
    def _create_task(self, mp, model_path: Path): ...

    def _base_options(self, mp, model_path: Path):
        delegate = getattr(mp.tasks.BaseOptions.Delegate, self.delegate)
        return mp.tasks.BaseOptions(model_asset_path=str(model_path), delegate=delegate)

    def get_capabilities(self) -> DetectorCapabilities:
        features = {
            EntityType.HAND: {"hands.entities", "hands.tracking", "hands.landmarks", "hands.handedness", "hands.bounding_box"},
            EntityType.FACE: {"face.entities", "face.tracking", "face.landmarks", "face.blendshapes", "face.bounding_box"},
            EntityType.BODY: {"body.entities", "body.tracking", "body.landmarks", "body.visibility", "body.presence", "body.bounding_box"},
            EntityType.OBJECT: {"objects.entities", "objects.tracking", "objects.classification", "objects.confidence", "objects.bounding_box"},
        }[self.entity_type]
        return DetectorCapabilities(entity_types=frozenset({self.entity_type}), landmarks=True,
                                    bounding_boxes=True, classifications=self.entity_type == EntityType.OBJECT,
                                    max_entities=self.max_entities, features=frozenset(features))

    def detect(self, frame: Frame):
        if self._task is None:
            raise PerceptionError(f"{self.task_name} detector is not initialized")
        if frame.timestamp < 0:
            raise PerceptionError("Frame timestamp must be non-negative")
        if (self._last_timestamp_seconds is not None
                and frame.timestamp <= self._last_timestamp_seconds):
            raise PerceptionError("Frame timestamps must increase strictly")
        timestamp_ms = _video_timestamp_ms(frame.timestamp, self._last_timestamp_ms)
        try:
            normalized = self._preprocessor.process(frame)
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=normalized.image)
            result = self._task.detect_for_video(mp_image, timestamp_ms)
        except Exception as exc:
            raise PerceptionError(f"{self.task_name} inference failed: {exc}") from exc
        self._last_timestamp_ms = timestamp_ms
        self._last_timestamp_seconds = frame.timestamp
        return result

    def process_frame(self, frame: Frame) -> DetectionBatch:
        result = self.detect(frame)
        if result is None:
            return DetectionBatch()
        try:
            return self._convert_result(result, frame)
        except Exception as exc:
            raise PerceptionError(f"Could not normalize {self.task_name} output: {exc}") from exc

    @abstractmethod
    def _convert_result(self, result, frame: Frame) -> DetectionBatch: ...

    def close(self) -> None:
        task, self._task = self._task, None
        self._mp = None
        self._last_timestamp_ms = -1
        self._last_timestamp_seconds = None
        if task is not None:
            try:
                task.close()
            except Exception as exc:
                raise PerceptionError(f"Could not close {self.task_name}: {exc}") from exc


class MediaPipeHandLandmarker(_MediaPipeTaskDetector):
    task_name = "mediapipe_hand_landmarker"
    entity_type = EntityType.HAND

    def _create_task(self, mp, model_path: Path):
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=self._base_options(mp, model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=self.max_entities,
            min_hand_detection_confidence=self.confidence_threshold,
            min_hand_presence_confidence=self.confidence_threshold,
            min_tracking_confidence=self.confidence_threshold,
        )
        return mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _convert_result(self, result, frame: Frame) -> DetectionBatch:
        detections = []
        for index, points in enumerate(result.hand_landmarks):
            categories = result.handedness[index] if index < len(result.handedness) else ()
            category = categories[0] if categories else None
            label = _category_name(category) or "hand"
            handedness_confidence = _category_score(category)
            landmarks = _landmarks(points, confidence=None, names=_hand_names())
            box = _bounds_from_landmarks(landmarks)
            if box is not None:
                detections.append(Detection(self.entity_type, label, None, box, landmarks,
                                            {"handedness": label,
                                             "handedness_confidence": handedness_confidence,
                                             "coordinate_space": "normalized_image"}, self.name,
                                            landmark_topology="hand_21"))
        return DetectionBatch(tuple(detections))


class MediaPipeFaceLandmarker(_MediaPipeTaskDetector):
    task_name = "mediapipe_face_landmarker"
    entity_type = EntityType.FACE

    def _create_task(self, mp, model_path: Path):
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=self._base_options(mp, model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=self.max_entities,
            min_face_detection_confidence=self.confidence_threshold,
            min_face_presence_confidence=self.confidence_threshold,
            min_tracking_confidence=self.confidence_threshold,
            output_face_blendshapes=True,
        )
        return mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def _convert_result(self, result, frame: Frame) -> DetectionBatch:
        detections = []
        for index, points in enumerate(result.face_landmarks):
            landmarks = _landmarks(points, confidence=None, names=())
            box = _bounds_from_landmarks(landmarks)
            if box is None:
                continue
            attrs = {}
            if index < len(getattr(result, "face_blendshapes", ())):
                attrs["blendshapes"] = { _category_name(item): _category_score(item)
                                          for item in result.face_blendshapes[index] }
            detections.append(Detection(self.entity_type, "face", None, box, landmarks, attrs, self.name,
                                        landmark_topology="face_478" if len(landmarks) == 478 else None))
        return DetectionBatch(tuple(detections))


class MediaPipePoseLandmarker(_MediaPipeTaskDetector):
    task_name = "mediapipe_pose_landmarker"
    entity_type = EntityType.BODY

    def _create_task(self, mp, model_path: Path):
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=self._base_options(mp, model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=self.max_entities,
            min_pose_detection_confidence=self.confidence_threshold,
            min_pose_presence_confidence=self.confidence_threshold,
            min_tracking_confidence=self.confidence_threshold,
        )
        return mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def _convert_result(self, result, frame: Frame) -> DetectionBatch:
        detections = []
        for points in result.pose_landmarks:
            confidences = [_visibility(point) for point in points]
            known = [value for value in confidences if value is not None]
            presences = [_presence(point) for point in points]
            known_presence = [value for value in presences if value is not None]
            landmarks = _landmarks(points, confidence=None, names=_POSE_NAMES, use_visibility=True)
            box = _bounds_from_landmarks(landmarks)
            if box is not None:
                detections.append(Detection(self.entity_type, "body", None, box, landmarks,
                                            {"landmark_count": len(landmarks),
                                             "coordinate_space": "normalized_image",
                                             "mean_landmark_visibility": sum(known) / len(known) if known else None,
                                             "mean_landmark_presence": sum(known_presence) / len(known_presence) if known_presence else None,
                                             "landmark_presence": presences}, self.name,
                                            landmark_topology="pose_33" if len(landmarks) == 33 else None))
        return DetectionBatch(tuple(detections))


class MediaPipeObjectDetector(_MediaPipeTaskDetector):
    task_name = "mediapipe_object_detector"
    entity_type = EntityType.OBJECT

    def _create_task(self, mp, model_path: Path):
        options = mp.tasks.vision.ObjectDetectorOptions(
            base_options=self._base_options(mp, model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            score_threshold=self.confidence_threshold,
            max_results=self.max_entities,
        )
        return mp.tasks.vision.ObjectDetector.create_from_options(options)

    def _convert_result(self, result, frame: Frame) -> DetectionBatch:
        detections = []
        for detection in result.detections:
            categories = detection.categories
            if not categories:
                continue
            category = max(categories, key=_category_score)
            box = detection.bounding_box
            bounds = _pixel_box(box.origin_x, box.origin_y, box.width, box.height, frame.width, frame.height)
            if bounds is None:
                continue
            label = _category_name(category) or "object"
            detections.append(Detection(self.entity_type, label, _category_score(category), bounds, (),
                                        {"class": label, "category_index": getattr(category, "index", None)}, self.name))
        return DetectionBatch(tuple(detections))


def _landmarks(points, *, confidence: float | None, names: tuple[str, ...], use_visibility: bool = False) -> tuple[Landmark, ...]:
    output = []
    for index, point in enumerate(points):
        point_confidence = _visibility(point) if use_visibility else confidence
        output.append(Landmark(name=names[index] if index < len(names) else f"landmark_{index}",
                               x=_clamp(float(point.x)), y=_clamp(float(point.y)),
                               z=float(point.z) if getattr(point, "z", None) is not None else None,
                               confidence=point_confidence,
                               visibility=_visibility(point), presence=_presence(point)))
    return tuple(output)


def _bounds_from_landmarks(points: tuple[Landmark, ...]) -> BoundingBox | None:
    if len(points) < 2:
        return None
    x_min, x_max = min(point.x for point in points), max(point.x for point in points)
    y_min, y_max = min(point.y for point in points), max(point.y for point in points)
    if x_min == x_max or y_min == y_max:
        return None
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _pixel_box(x: float, y: float, width: float, height: float, image_width: int, image_height: int) -> BoundingBox | None:
    x1, y1 = _clamp(x / image_width), _clamp(y / image_height)
    x2, y2 = _clamp((x + width) / image_width), _clamp((y + height) / image_height)
    if x1 >= x2 or y1 >= y2:
        return None
    return BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2)


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def _category_name(category) -> str | None:
    return getattr(category, "category_name", getattr(category, "display_name", None)) if category is not None else None


def _category_score(category) -> float | None:
    if category is None:
        return None
    score = getattr(category, "score", None)
    return float(score) if score is not None else None


def _visibility(point) -> float | None:
    value = getattr(point, "visibility", None)
    return float(value) if value is not None else None


def _presence(point) -> float | None:
    value = getattr(point, "presence", None)
    return float(value) if value is not None else None


def _hand_names() -> tuple[str, ...]:
    return ("wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_mcp", "index_pip",
            "index_dip", "index_tip", "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
            "ring_mcp", "ring_pip", "ring_dip", "ring_tip", "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip")

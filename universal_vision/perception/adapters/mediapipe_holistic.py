"""Optional MediaPipe Holistic Tasks backend with explicit bundle path."""

from pathlib import Path

from universal_vision.core.exceptions import PerceptionError
from universal_vision.perception.frames import Frame
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.perception.preprocessing import FramePreprocessor
from universal_vision.scene.entities import EntityType
from universal_vision.scene.observations import Landmark


_POSE_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)
_HAND_NAMES = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip", "index_mcp", "index_pip",
    "index_dip", "index_tip", "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip", "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)


class MediaPipeHolisticBackend:
    """Single-subject pose, face, and left/right hand landmark backend.

    World-coordinate landmarks are intentionally deferred: ``Landmark`` currently
    requires normalized image-space x/y, while Holistic world x/y are meters.
    The normalized landmark z value is retained with its upstream reference frame
    recorded in detection attributes.
    """

    name = "mediapipe_holistic"

    def __init__(self, model_path: str | Path, *, confidence_threshold: float = 0.5,
                 output_face_blendshapes: bool = False, delegate: str = "CPU") -> None:
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be within [0, 1]")
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.output_face_blendshapes = output_face_blendshapes
        if delegate not in {"CPU", "GPU"}:
            raise ValueError("delegate must be CPU or GPU")
        self.delegate = delegate
        self._preprocessor = FramePreprocessor(output_color_space="RGB")
        self._mp = None
        self._task = None
        self._last_timestamp_ms = -1

    def get_capabilities(self) -> DetectorCapabilities:
        features = {
            "body.entities", "body.landmarks", "body.bounding_box", "body.tracking",
            "face.entities", "face.landmarks", "face.bounding_box", "face.tracking",
            "hands.entities", "hands.landmarks", "hands.bounding_box", "hands.tracking",
            "hands.handedness",
        }
        if self.output_face_blendshapes:
            features.add("face.blendshapes")
        return DetectorCapabilities(
            entity_types=frozenset({EntityType.BODY, EntityType.FACE, EntityType.HAND}),
            landmarks=True, bounding_boxes=True, max_entities=4, features=frozenset(features),
        )

    def initialize(self) -> None:
        if self._task is not None:
            return
        if not self.model_path.is_file():
            raise PerceptionError(f"{self.name} model bundle file not found: {self.model_path}")
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise PerceptionError("MediaPipe Holistic requires the optional 'mediapipe>=0.10.33' dependency") from exc
        vision = getattr(getattr(mp, "tasks", None), "vision", None)
        required = ("HolisticLandmarker", "HolisticLandmarkerOptions", "RunningMode")
        missing = [name for name in required if vision is None or not hasattr(vision, name)]
        if vision is not None and hasattr(vision, "RunningMode") and not hasattr(vision.RunningMode, "VIDEO"):
            missing.append("RunningMode.VIDEO")
        if missing:
            raise PerceptionError(
                "Installed MediaPipe does not expose required Holistic API: " + ", ".join(missing)
                + ". Install the optional extra with mediapipe>=0.10.33; UVL will not upgrade it automatically."
            )
        try:
            options = vision.HolisticLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=getattr(mp.tasks.BaseOptions.Delegate, self.delegate),
                ),
                running_mode=vision.RunningMode.VIDEO,
                min_face_detection_confidence=self.confidence_threshold,
                min_face_presence_confidence=self.confidence_threshold,
                min_pose_detection_confidence=self.confidence_threshold,
                min_pose_presence_confidence=self.confidence_threshold,
                min_hand_landmarks_confidence=self.confidence_threshold,
                output_face_blendshapes=self.output_face_blendshapes,
                output_pose_segmentation_masks=False,
            )
            self._task = vision.HolisticLandmarker.create_from_options(options)
            self._mp = mp
        except Exception as exc:
            self._task = None
            self._mp = None
            raise PerceptionError(f"Could not load {self.name} model bundle {self.model_path}: {exc}") from exc

    def detect(self, frame: Frame):
        if self._task is None:
            raise PerceptionError(f"{self.name} is not initialized")
        timestamp_ms = round(frame.timestamp * 1000)
        if timestamp_ms <= self._last_timestamp_ms:
            raise PerceptionError("MediaPipe video timestamps must increase strictly in milliseconds")
        try:
            normalized = self._preprocessor.process(frame)
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=normalized.image)
            result = self._task.detect_for_video(image, timestamp_ms)
        except Exception as exc:
            raise PerceptionError(f"{self.name} inference failed: {exc}") from exc
        self._last_timestamp_ms = timestamp_ms
        return result

    def process_frame(self, frame: Frame) -> DetectionBatch:
        result = self.detect(frame)
        return self._convert_result(result)

    def _convert_result(self, result) -> DetectionBatch:
        detections = []
        pose = getattr(result, "pose_landmarks", None) or ()
        if pose:
            landmarks = _convert_landmarks(pose, _POSE_NAMES, use_visibility=True)
            box = _bounds(landmarks)
            if box is not None:
                visibility = [getattr(point, "visibility", None) for point in pose]
                presence = [getattr(point, "presence", None) for point in pose]
                detections.append(Detection(
                    EntityType.BODY, "body", None, box, landmarks,
                    {"landmark_count": len(landmarks), "z_reference": "midpoint_of_hips",
                     "coordinate_space": "normalized_image",
                     "mean_landmark_visibility": _mean(visibility),
                     "mean_landmark_presence": _mean(presence)}, self.name,
                    landmark_topology="pose_33" if len(landmarks) == 33 else None,
                ))

        face = getattr(result, "face_landmarks", None) or ()
        if face:
            landmarks = _convert_landmarks(face, ())
            box = _bounds(landmarks)
            if box is not None:
                attributes = {"z_reference": "center_of_head"}
                blendshapes = getattr(result, "face_blendshapes", None)
                if self.output_face_blendshapes and blendshapes:
                    attributes["blendshapes"] = {
                        _category_name(item) or f"category_{index}": _category_score(item)
                        for index, item in enumerate(blendshapes)
                    }
                detections.append(Detection(EntityType.FACE, "face", None, box, landmarks,
                                            attributes, self.name,
                                            landmark_topology="face_478" if len(landmarks) == 478 else None))

        for side, field in (("left", "left_hand_landmarks"), ("right", "right_hand_landmarks")):
            points = getattr(result, field, None) or ()
            if not points:
                continue
            landmarks = _convert_landmarks(points, _HAND_NAMES)
            box = _bounds(landmarks)
            if box is not None:
                detections.append(Detection(EntityType.HAND, side, None, box, landmarks,
                    {"handedness": side, "z_reference": "wrist",
                     "coordinate_space": "normalized_image"},
                                            self.name,
                                            landmark_topology="hand_21" if len(landmarks) == 21 else None))
        return DetectionBatch(tuple(detections))

    def close(self) -> None:
        task, self._task = self._task, None
        self._mp = None
        self._last_timestamp_ms = -1
        if task is not None:
            try:
                task.close()
            except Exception as exc:
                raise PerceptionError(f"Could not close {self.name}: {exc}") from exc


def _convert_landmarks(points, names: tuple[str, ...], *, use_visibility: bool = False) -> tuple[Landmark, ...]:
    output = []
    for index, point in enumerate(points):
        x, y = float(point.x), float(point.y)
        if not (-float("inf") < x < float("inf") and -float("inf") < y < float("inf")):
            continue
        confidence = getattr(point, "visibility", None) if use_visibility else None
        output.append(Landmark(name=names[index] if index < len(names) else f"landmark_{index}",
                               x=min(1.0, max(0.0, x)), y=min(1.0, max(0.0, y)),
                               z=float(point.z) if getattr(point, "z", None) is not None else None,
                               confidence=confidence,
                               visibility=getattr(point, "visibility", None),
                               presence=getattr(point, "presence", None)))
    return tuple(output)


def _bounds(points: tuple[Landmark, ...]):
    if len(points) < 2:
        return None
    from universal_vision.scene.observations import BoundingBox
    x_min, x_max = min(item.x for item in points), max(item.x for item in points)
    y_min, y_max = min(item.y for item in points), max(item.y for item in points)
    if x_min >= x_max or y_min >= y_max:
        return None
    return BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)


def _mean(values) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _category_name(category):
    return getattr(category, "category_name", getattr(category, "display_name", None))


def _category_score(category):
    score = getattr(category, "score", None)
    return float(score) if score is not None else None

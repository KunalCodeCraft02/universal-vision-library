"""Compare direct MediaPipe, the UVL adapter, and the public pipeline on identical frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

import universal_vision as uv
from universal_vision.core.exceptions import PerceptionError
from universal_vision.perception.adapters.mediapipe_tasks import MediaPipeHandLandmarker
from universal_vision.perception.adapters.mediapipe_tasks import _video_timestamp_ms
from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.sources import OpenCVCameraSource, VideoFileSource
from universal_vision.scene.entities import EntityType
from universal_vision.scene.scene_state import SceneState


_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL = _ROOT / "models" / "hand_landmarker.task"
_DEFAULT_VIDEO = _ROOT / "data" / "videos" / "hand_gestures.mp4"
_MAX_SECONDS = 10.0
_DEFAULT_CAMERA_FRAMES = 240
_DEFAULT_VIDEO_FRAMES = 12
_HAND_RULE = {
    "rule_id": "phase11_2_2_hand_presence",
    "event_name": "hand_detected",
    "condition": {
        "kind": "CONDITION",
        "operator": "ENTITY_PRESENT",
        "entity_type": "hand",
    },
}


def _emit(record: dict[str, Any]) -> None:
    print(json.dumps(record, sort_keys=True, allow_nan=False), flush=True)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model:
        for chunk in iter(lambda: model.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _property_status(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "unavailable"
    if value < 0:
        return "negative_backend_value_support_unknown"
    if value == 0:
        return "zero_reported_support_ambiguous"
    return "reported"


def _capture_property(capture, cv2, name: str) -> dict[str, Any]:
    prop_id = getattr(cv2, name)
    try:
        value = float(capture.get(prop_id))
    except cv2.error as exc:
        return {"property_id": prop_id, "value": None, "status": "read_error",
                "error": f"{type(exc).__name__}: {exc}"}
    if not math.isfinite(value):
        value = None
    return {"property_id": prop_id, "value": value, "status": _property_status(value)}


def _fourcc_text(value: float | None) -> str | None:
    if value is None or not math.isfinite(value) or value <= 0:
        return None
    code = int(value)
    characters = bytes((code >> shift) & 0xFF for shift in (0, 8, 16, 24))
    if any(character < 0x20 or character > 0x7E for character in characters):
        return None
    return characters.decode("ascii").rstrip(" ")


def _capture_info(capture, cv2, *, source: str, camera_index: int | None = None) -> dict[str, Any]:
    names = (
        "CAP_PROP_FRAME_WIDTH",
        "CAP_PROP_FRAME_HEIGHT",
        "CAP_PROP_FPS",
        "CAP_PROP_FOURCC",
        "CAP_PROP_AUTO_EXPOSURE",
        "CAP_PROP_EXPOSURE",
        "CAP_PROP_AUTOFOCUS",
        "CAP_PROP_FOCUS",
        "CAP_PROP_GAIN",
    )
    properties = {name.removeprefix("CAP_PROP_").lower(): _capture_property(capture, cv2, name)
                  for name in names if hasattr(cv2, name)}
    backend = None
    backend_error = None
    try:
        backend = capture.getBackendName()
    except cv2.error as exc:
        backend_error = f"{type(exc).__name__}: {exc}"
    fourcc = properties.get("fourcc", {}).get("value")
    return {
        "source": source,
        "camera_index": camera_index,
        "backend": backend,
        "backend_error": backend_error,
        "properties": properties,
        "fourcc_text": _fourcc_text(fourcc),
        "property_note": (
            "Values are reported verbatim. OpenCV/backend zero values can mean unsupported "
            "or a valid backend-specific value; zero is not classified as unsupported. "
            "Negative values are also backend-specific and are not assumed to be valid settings."
        ),
    }


def _direct_rgb(frame: Frame) -> np.ndarray:
    image = np.asarray(frame.image)
    if frame.color_space == "BGR":
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"BGR frame must have three channels; got shape {image.shape}")
        return image[..., ::-1].copy()
    if frame.color_space == "RGB":
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"RGB frame must have three channels; got shape {image.shape}")
        return image.copy()
    raise ValueError(f"Direct MediaPipe hand input requires a color frame, got {frame.color_space}")


def _rgb_comparison(direct_rgb: np.ndarray, adapter_rgb: np.ndarray) -> dict[str, Any]:
    direct = np.ascontiguousarray(direct_rgb)
    adapted = np.ascontiguousarray(adapter_rgb)
    same_shape = direct.shape == adapted.shape
    same_dtype = direct.dtype == adapted.dtype
    result: dict[str, Any] = {
        "direct_shape": list(direct.shape),
        "adapter_shape": list(adapted.shape),
        "direct_dtype": str(direct.dtype),
        "adapter_dtype": str(adapted.dtype),
        "direct_sha256": _sha256(direct.tobytes()),
        "adapter_sha256": _sha256(adapted.tobytes()),
        "shape_equal": same_shape,
        "dtype_equal": same_dtype,
        "exact_equal": False,
        "different_channel_values": None,
        "max_absolute_difference": None,
        "mean_absolute_difference": None,
        "direct_first_pixel_rgb": direct[0, 0].tolist() if direct.size else None,
        "adapter_first_pixel_rgb": adapted[0, 0].tolist() if adapted.size else None,
    }
    if same_shape and same_dtype:
        difference = np.abs(direct.astype(np.int16) - adapted.astype(np.int16))
        result.update({
            "exact_equal": bool(np.array_equal(direct, adapted)),
            "different_channel_values": int(np.count_nonzero(difference)),
            "max_absolute_difference": int(difference.max()) if difference.size else 0,
            "mean_absolute_difference": float(difference.mean()) if difference.size else 0.0,
        })
    return result


def _frame_metrics(frame: Frame, cv2) -> dict[str, Any]:
    image = np.asarray(frame.image)
    if image.ndim == 2:
        gray = image
        channels = 1
    elif image.ndim == 3:
        channels = int(image.shape[2])
        if frame.color_space == "BGR":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif frame.color_space == "RGB":
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            raise ValueError(f"Cannot calculate grayscale metrics for {frame.color_space} frame")
    else:
        raise ValueError(f"Unsupported frame shape: {image.shape}")
    thumbnail = cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA)
    focus_score = float(cv2.Laplacian(thumbnail, cv2.CV_64F).var())
    return {
        "frame_id": frame.frame_id,
        "timestamp_seconds": frame.timestamp,
        "width": frame.width,
        "height": frame.height,
        "shape": list(image.shape),
        "channels": channels,
        "dtype": str(image.dtype),
        "frame_color_space": frame.color_space,
        "image_orientation": "no orientation transform applied by the UVL source or diagnostic",
        "mirrored": False,
        "raw_sha256": _sha256(np.ascontiguousarray(image).tobytes()),
        "mean_brightness": float(image.mean()),
        "contrast_stddev": float(image.std()),
        "intensity_min": int(image.min()),
        "intensity_max": int(image.max()),
        "blur_focus_indicator": {
            "metric": "variance_of_laplacian_on_64x48_grayscale",
            "score": focus_score,
            "interpretation": "relative sharpness indicator; no absolute threshold",
        },
    }


def _freeze_frame(frame: Frame) -> Frame:
    return Frame(
        image=np.asarray(frame.image).copy(),
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        color_space=frame.color_space,
        source=frame.source,
        stream_id=frame.stream_id,
    )


def _media_pipe_timestamp_records(frames: list[Frame]):
    """Apply the adapter's millisecond mapping without changing captured Frame timestamps."""
    records = []
    source_intervals_ms = []
    task_intervals_ms = []
    previous_source_timestamp: float | None = None
    previous_task_ms = -1
    adjusted_count = 0
    maximum_adjustment_ms = 0
    for frame in frames:
        source_timestamp = frame.timestamp
        requested_ms = round(source_timestamp * 1000)
        task_timestamp_ms = _video_timestamp_ms(source_timestamp, previous_task_ms)
        adjustment_ms = task_timestamp_ms - requested_ms
        if adjustment_ms:
            adjusted_count += 1
            maximum_adjustment_ms = max(maximum_adjustment_ms, adjustment_ms)
        if previous_source_timestamp is not None:
            source_intervals_ms.append((source_timestamp - previous_source_timestamp) * 1000)
            task_intervals_ms.append(task_timestamp_ms - previous_task_ms)
        records.append({
            "frame_id": frame.frame_id,
            "source_timestamp_seconds": source_timestamp,
            "source_timestamp_rounded_ms": requested_ms,
            "mediapipe_timestamp_ms": task_timestamp_ms,
            "timestamp_adjustment_ms": adjustment_ms,
        })
        previous_source_timestamp = source_timestamp
        previous_task_ms = task_timestamp_ms

    def interval_summary(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"min": None, "mean": None, "max": None}
        return {"min": min(values), "mean": sum(values) / len(values), "max": max(values)}

    summary = {
        "frames_with_collision_adjustment": adjusted_count,
        "max_timestamp_adjustment_ms": maximum_adjustment_ms,
        "source_timestamp_interval_ms": interval_summary(source_intervals_ms),
        "mediapipe_timestamp_interval_ms": interval_summary(task_intervals_ms),
    }
    return records, summary


def _camera_frames(camera_index: int, max_frames: int, duration: float, *, show_preview: bool):
    import cv2

    source = OpenCVCameraSource(camera_index)
    frames: list[Frame] = []
    capture_error = None
    preview_error = None
    stop_reason = "frame_limit"
    preview_active = show_preview
    window_name = "UVL Phase 11.2.2 Same-Frame Capture"
    started = time.monotonic()
    try:
        source.initialize()
    except PerceptionError as exc:
        _emit({"type": "camera_open_error", "camera_index": camera_index,
               "error_type": type(exc).__name__, "error": str(exc)})
        return frames, {}, f"{type(exc).__name__}: {exc}"

    capture = source._capture
    if capture is None:
        source.close()
        raise RuntimeError("Camera source initialized without an OpenCV capture")
    capture_info = _capture_info(capture, cv2, source="camera", camera_index=camera_index)
    _emit({"type": "capture_open", **capture_info})
    try:
        while len(frames) < max_frames and time.monotonic() - started < duration:
            try:
                frame = source.read()
            except PerceptionError as exc:
                capture_error = f"{type(exc).__name__}: {exc}"
                _emit({"type": "camera_read_error", "error_type": type(exc).__name__,
                       "error": str(exc)})
                stop_reason = "read_error"
                break
            if frame is None:
                capture_error = "Camera source returned no frame"
                stop_reason = "empty_frame"
                break
            stable_frame = _freeze_frame(frame)
            frames.append(stable_frame)
            if preview_active:
                try:
                    cv2.imshow(window_name, np.asarray(stable_frame.image))
                    key = cv2.waitKey(1) & 0xFF
                    if key in {ord("q"), 27}:
                        stop_reason = "operator_quit"
                        break
                except cv2.error as exc:
                    preview_error = f"{type(exc).__name__}: {exc}"
                    preview_active = False
                    _emit({"type": "preview_unavailable", "error_type": type(exc).__name__,
                           "error": str(exc)})
            if time.monotonic() - started >= duration:
                stop_reason = "duration_limit"
                break
        else:
            if time.monotonic() - started >= duration:
                stop_reason = "duration_limit"
    finally:
        source.close()
        if show_preview:
            try:
                cv2.destroyWindow(window_name)
            except cv2.error as exc:
                if preview_error is None:
                    preview_error = f"{type(exc).__name__}: {exc}"
    capture_info.update({
        "frames_captured": len(frames),
        "capture_elapsed_seconds": time.monotonic() - started,
        "duration_limit_seconds": duration,
        "stop_reason": stop_reason,
        "camera_released": source._capture is None,
        "capture_error": capture_error,
        "preview_error": preview_error,
    })
    _emit({"type": "capture_summary", **capture_info})
    return frames, capture_info, capture_error


def _video_frames(video_path: Path, max_frames: int):
    import cv2

    source = VideoFileSource(video_path)
    frames: list[Frame] = []
    try:
        source.initialize()
        capture = source._capture
        if capture is None:
            raise RuntimeError("Video source initialized without an OpenCV capture")
        capture_info = _capture_info(capture, cv2, source="video")
        _emit({"type": "capture_open", **capture_info})
        while len(frames) < max_frames:
            frame = source.read()
            if frame is None:
                break
            frames.append(_freeze_frame(frame))
    finally:
        source.close()
    capture_info.update({"frames_captured": len(frames), "camera_released": True})
    _emit({"type": "capture_summary", **capture_info})
    return frames, capture_info


def _direct_hands(result) -> list[dict[str, Any]]:
    hands = []
    for index, landmarks in enumerate(result.hand_landmarks):
        categories = result.handedness[index] if index < len(result.handedness) else ()
        category = categories[0] if categories else None
        points = [(float(point.x), float(point.y),
                   float(point.z) if getattr(point, "z", None) is not None else None)
                  for point in landmarks]
        confidence = getattr(category, "score", None)
        hands.append({
            "landmark_count": len(points),
            "topology": "hand_21" if len(points) == 21 else None,
            "coordinates_valid": all(
                math.isfinite(point[0]) and math.isfinite(point[1])
                and 0 <= point[0] <= 1 and 0 <= point[1] <= 1
                and (point[2] is None or math.isfinite(point[2]))
                for point in points
            ),
            "handedness": getattr(category, "category_name", None),
            "handedness_confidence": float(confidence) if confidence is not None else None,
            "_points": points,
        })
    return hands


def _adapter_hands(batch) -> list[dict[str, Any]]:
    hands = []
    for detection in batch.detections:
        points = [(float(point.x), float(point.y),
                   float(point.z) if point.z is not None else None)
                  for point in detection.landmarks]
        handedness_confidence = detection.attributes.get("handedness_confidence")
        hands.append({
            "landmark_count": len(points),
            "topology": detection.landmark_topology,
            "coordinates_valid": all(
                math.isfinite(point[0]) and math.isfinite(point[1])
                and 0 <= point[0] <= 1 and 0 <= point[1] <= 1
                and (point[2] is None or math.isfinite(point[2]))
                for point in points
            ),
            "handedness": detection.attributes.get("handedness"),
            "handedness_confidence": handedness_confidence,
            "detection_confidence": detection.confidence,
            "_points": points,
        })
    return hands


def _landmark_comparisons(first: list[dict[str, Any]], second: list[dict[str, Any]]):
    comparisons = []
    for index, (left, right) in enumerate(zip(first, second)):
        left_points, right_points = left["_points"], right["_points"]
        differences = []
        if len(left_points) == len(right_points):
            for left_point, right_point in zip(left_points, right_points):
                for left_value, right_value in zip(left_point, right_point):
                    if left_value is not None and right_value is not None:
                        differences.append(abs(left_value - right_value))
        comparisons.append({
            "hand_index": index,
            "landmark_count_equal": len(left_points) == len(right_points),
            "max_absolute_coordinate_difference": max(differences) if differences else None,
            "coordinates_match_within_1e-6": (
                len(left_points) == len(right_points)
                and bool(differences)
                and max(differences) <= 1e-6
            ),
        })
    return comparisons


def _public_scene_hands(scene: SceneState) -> list[dict[str, Any]]:
    hand_ids = {entity.entity_id for entity in scene.entities
                if entity.entity_type == EntityType.HAND}
    hands = []
    for observation in scene.observations:
        if observation.entity_id not in hand_ids:
            continue
        points = [(float(point.x), float(point.y),
                   float(point.z) if point.z is not None else None)
                  for point in observation.landmarks]
        hands.append({
            "landmark_count": len(points),
            "topology": observation.landmark_topology,
            "coordinates_valid": all(
                math.isfinite(point[0]) and math.isfinite(point[1])
                and 0 <= point[0] <= 1 and 0 <= point[1] <= 1
                and (point[2] is None or math.isfinite(point[2]))
                for point in points
            ),
            "handedness": observation.attributes.get("handedness"),
            "handedness_confidence": observation.attributes.get("handedness_confidence"),
            "detection_confidence": observation.confidence,
            "_points": points,
        })
    return hands


class _RecordingTask:
    def __init__(self, task) -> None:
        self._task = task
        self.latest_rgb: np.ndarray | None = None
        self.latest_timestamp_ms: int | None = None

    def detect_for_video(self, image, timestamp_ms: int):
        self.latest_rgb = np.asarray(image.numpy_view()).copy()
        self.latest_timestamp_ms = timestamp_ms
        return self._task.detect_for_video(image, timestamp_ms)

    def close(self) -> None:
        self._task.close()


class _RecordingManager(PerceptionManager):
    def __init__(self) -> None:
        super().__init__()
        self.scenes: list[tuple[SceneState, float]] = []

    def process_frame(self, frame: Frame) -> SceneState:
        started = time.perf_counter()
        scene = super().process_frame(frame)
        self.scenes.append((scene, (time.perf_counter() - started) * 1000))
        return scene


class _BufferedCameraSource(OpenCVCameraSource):
    def __init__(self, frames: list[Frame]) -> None:
        super().__init__(camera_index=0)
        self._frames = frames
        self._cursor = 0

    def initialize(self) -> None:
        self._cursor = 0

    def read(self) -> Frame | None:
        if self._cursor >= len(self._frames):
            return None
        frame = self._frames[self._cursor]
        self._cursor += 1
        return frame

    def close(self) -> None:
        self._cursor = len(self._frames)


class _BufferedVideoSource(VideoFileSource):
    def __init__(self, path: Path, frames: list[Frame]) -> None:
        super().__init__(path)
        self._frames = frames
        self._cursor = 0

    def initialize(self) -> None:
        self._cursor = 0

    def read(self) -> Frame | None:
        if self._cursor >= len(self._frames):
            return None
        frame = self._frames[self._cursor]
        self._cursor += 1
        return frame

    def close(self) -> None:
        self._cursor = len(self._frames)


def _run_direct_and_adapter(frames: list[Frame], model_path: Path,
                            timestamp_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import cv2
    import mediapipe as mp

    base_options = mp.tasks.BaseOptions(
        model_asset_path=str(model_path),
        delegate=mp.tasks.BaseOptions.Delegate.CPU,
    )
    direct_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=4,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    direct = mp.tasks.vision.HandLandmarker.create_from_options(direct_options)
    adapter = MediaPipeHandLandmarker(model_path, max_entities=4,
                                      confidence_threshold=0.5, delegate="CPU")
    try:
        adapter.initialize()
        original_task = adapter._task
        if original_task is None:
            raise RuntimeError("UVL hand adapter initialized without a MediaPipe task")
        recorder = _RecordingTask(original_task)
        adapter._task = recorder
        _emit({
            "type": "model_configuration",
            "model_path": str(model_path),
            "model_size_bytes": model_path.stat().st_size,
            "model_sha256": _file_sha256(model_path),
            "mediapipe_version": mp.__version__,
            "opencv_version": cv2.__version__,
            "running_mode": "VIDEO",
            "image_format": "SRGB (three-channel RGB pixel order)",
            "timestamp_requirement": "integer milliseconds, strictly increasing per task",
            "timestamp_collision_policy": (
                "advance only the MediaPipe timestamp by 1ms when rounded source timestamps "
                "collide; preserve the captured Frame timestamp"
            ),
            "delegate": "CPU",
            "max_hands": 4,
            "min_hand_detection_confidence": 0.5,
            "min_hand_presence_confidence": 0.5,
            "min_tracking_confidence": 0.5,
        })
        output = []
        for frame in frames:
            timestamp_record = timestamp_records[len(output)]
            timestamp_ms = timestamp_record["mediapipe_timestamp_ms"]
            direct_rgb = _direct_rgb(frame)
            direct_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=direct_rgb)
            direct_started = time.perf_counter()
            direct_result = direct.detect_for_video(direct_image, timestamp_ms)
            direct_elapsed_ms = (time.perf_counter() - direct_started) * 1000
            direct_hands = _direct_hands(direct_result)

            recorder.latest_rgb = None
            adapter_started = time.perf_counter()
            batch = adapter.process_frame(frame)
            adapter_elapsed_ms = (time.perf_counter() - adapter_started) * 1000
            if recorder.latest_rgb is None:
                raise RuntimeError("UVL adapter did not pass an image to MediaPipe")
            if recorder.latest_timestamp_ms != timestamp_ms:
                raise RuntimeError(
                    f"UVL adapter timestamp {recorder.latest_timestamp_ms} ms did not match "
                    f"direct MediaPipe timestamp {timestamp_ms} ms for {frame.frame_id!r}"
                )
            adapter_hands = _adapter_hands(batch)
            rgb_comparison = _rgb_comparison(direct_rgb, recorder.latest_rgb)
            image_metrics = _frame_metrics(frame, cv2)
            output.append({
                "type": "frame_comparison",
                "frame_id": frame.frame_id,
                "timestamp_seconds": frame.timestamp,
                "timestamp_ms": timestamp_ms,
                "source_timestamp_seconds": timestamp_record["source_timestamp_seconds"],
                "source_timestamp_rounded_ms": timestamp_record["source_timestamp_rounded_ms"],
                "timestamp_adjustment_ms": timestamp_record["timestamp_adjustment_ms"],
                "adapter_timestamp_ms": recorder.latest_timestamp_ms,
                "image": image_metrics,
                "rgb_preprocessing": rgb_comparison,
                "direct_mediapipe": {
                    "detection_count": len(direct_hands),
                    "inference_ms": direct_elapsed_ms,
                    "hands": [{key: value for key, value in hand.items() if key != "_points"}
                              for hand in direct_hands],
                },
                "uvl_adapter": {
                    "detection_count": len(adapter_hands),
                    "inference_ms": adapter_elapsed_ms,
                    "hands": [{key: value for key, value in hand.items() if key != "_points"}
                              for hand in adapter_hands],
                },
                "direct_to_adapter_landmarks": _landmark_comparisons(direct_hands, adapter_hands),
                "_adapter_point_sets": [hand["_points"] for hand in adapter_hands],
            })
    finally:
        direct.close()
        adapter.close()
    return output


def _run_public_pipeline(frames: list[Frame], source_name: str, video_path: Path,
                         model_path: Path) -> tuple[int, list[tuple[SceneState, float]], list[dict[str, Any]], tuple[str, ...], int]:
    manager = _RecordingManager()
    manager.register(MediaPipeHandLandmarker(model_path, max_entities=4,
                                             confidence_threshold=0.5, delegate="CPU"))
    source = (_BufferedCameraSource(frames) if source_name == "camera"
              else _BufferedVideoSource(video_path, frames))
    vision = uv.create(rule=_HAND_RULE, source=source, manager=manager)
    callbacks: list[dict[str, Any]] = []

    def on_hand_detected(event) -> None:
        callbacks.append({
            "event_name": event.name,
            "timestamp": event.timestamp,
            "entity_ids": list(event.entity_ids),
            "rule_id": event.data.get("rule_id"),
        })

    vision.on("hand_detected", on_hand_detected)
    processed = vision.start(max_frames=len(frames))
    return processed, manager.scenes, callbacks, vision.callback_errors, vision.dropped_events


def _apply_public_results(rows: list[dict[str, Any]], frames: list[Frame],
                          scenes: list[tuple[SceneState, float]]) -> None:
    by_id = {scene.frame_id: (scene, elapsed_ms) for scene, elapsed_ms in scenes}
    for row, frame in zip(rows, frames):
        adapter_hands = [{"_points": points} for points in row.pop("_adapter_point_sets")]
        scene_entry = by_id.get(frame.frame_id)
        if scene_entry is None:
            row["public_pipeline"] = {
                "scene_received": False,
                "detection_count": None,
                "adapter_to_scene_landmarks": [],
            }
            continue
        scene, elapsed_ms = scene_entry
        public_hands = _public_scene_hands(scene)
        row["public_pipeline"] = {
            "scene_received": True,
            "entity_count": len(scene.entities),
            "detection_count": len(public_hands),
            "processing_ms": elapsed_ms,
            "adapter_to_scene_landmarks": _landmark_comparisons(adapter_hands, public_hands),
            "hands": [{key: value for key, value in hand.items() if key != "_points"}
                      for hand in public_hands],
        }


def _image_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    images = [row["image"] for row in rows]
    brightness = [image["mean_brightness"] for image in images]
    contrasts = [image["contrast_stddev"] for image in images]
    focus_scores = [image["blur_focus_indicator"]["score"] for image in images]
    raw_hashes = [image["raw_sha256"] for image in images]
    return {
        "dimensions": sorted({(image["width"], image["height"]) for image in images}),
        "channel_counts": sorted({image["channels"] for image in images}),
        "dtypes": sorted({image["dtype"] for image in images}),
        "frame_color_spaces": sorted({image["frame_color_space"] for image in images}),
        "mean_frame_brightness": sum(brightness) / len(brightness) if brightness else None,
        "frame_mean_brightness_min": min(brightness) if brightness else None,
        "frame_mean_brightness_max": max(brightness) if brightness else None,
        "mean_frame_contrast_stddev": sum(contrasts) / len(contrasts) if contrasts else None,
        "mean_blur_focus_indicator": sum(focus_scores) / len(focus_scores) if focus_scores else None,
        "identical_full_resolution_adjacent_frame_pairs": sum(
            first == second for first, second in zip(raw_hashes, raw_hashes[1:])
        ),
        "image_orientation": "no orientation transform applied by the UVL source or diagnostic",
        "mirrored": False,
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("camera", "video"), required=True)
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--video", type=Path, default=_DEFAULT_VIDEO, help="local positive-control video")
    parser.add_argument("--model", type=Path, default=_DEFAULT_MODEL, help="existing local hand model")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--duration", type=float, default=_MAX_SECONDS,
                        help="camera capture limit in seconds (maximum 10)")
    parser.add_argument("--preview", action="store_true",
                        help="show raw camera frames during bounded capture when GUI support is available")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("--camera must be non-negative")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not math.isfinite(args.duration) or not 0 < args.duration <= _MAX_SECONDS:
        parser.error("--duration must be greater than 0 and at most 10 seconds")
    args.model = args.model.resolve()
    if not args.model.is_file():
        parser.error(f"Hand Landmarker model does not exist: {args.model}")
    args.video = args.video.resolve()
    if args.source == "video" and not args.video.is_file():
        parser.error(f"Video does not exist: {args.video}")
    if args.max_frames is None:
        args.max_frames = _DEFAULT_CAMERA_FRAMES if args.source == "camera" else _DEFAULT_VIDEO_FRAMES
    return args


def main() -> int:
    args = _arguments()
    if args.source == "camera":
        frames, capture_info, capture_error = _camera_frames(
            args.camera, args.max_frames, args.duration, show_preview=args.preview
        )
    else:
        frames, capture_info = _video_frames(args.video, args.max_frames)
        capture_error = None
    if not frames:
        _emit({"type": "diagnostic_blocked", "source": args.source, "frames_captured": 0,
               "capture_error": capture_error or "No frames were captured",
               "capture_info": capture_info})
        return 1

    timestamp_records, timestamp_summary = _media_pipe_timestamp_records(frames)
    _emit({"type": "timestamp_mapping", **timestamp_summary})
    rows = _run_direct_and_adapter(frames, args.model, timestamp_records)
    processed, scenes, callbacks, callback_errors, dropped_events = _run_public_pipeline(
        frames, args.source, args.video, args.model
    )
    _apply_public_results(rows, frames, scenes)
    for row in rows:
        _emit(row)

    counts = {
        "frames_captured": len(frames),
        "frames_processed_publicly": processed,
        "direct_mediapipe_positive_frames": sum(
            row["direct_mediapipe"]["detection_count"] > 0 for row in rows
        ),
        "uvl_adapter_positive_frames": sum(row["uvl_adapter"]["detection_count"] > 0 for row in rows),
        "public_pipeline_positive_frames": sum(
            row.get("public_pipeline", {}).get("detection_count", 0) > 0 for row in rows
        ),
        "rgb_preprocessing_exact_match_frames": sum(
            row["rgb_preprocessing"]["exact_equal"] for row in rows
        ),
        "rgb_preprocessing_mismatch_frames": sum(
            not row["rgb_preprocessing"]["exact_equal"] for row in rows
        ),
        "direct_adapter_detection_count_match_frames": sum(
            row["direct_mediapipe"]["detection_count"] == row["uvl_adapter"]["detection_count"]
            for row in rows
        ),
        "direct_adapter_timestamp_match_frames": sum(
            row["timestamp_ms"] == row["adapter_timestamp_ms"] for row in rows
        ),
        "adapter_public_detection_count_match_frames": sum(
            row.get("public_pipeline", {}).get("scene_received", False)
            and row["uvl_adapter"]["detection_count"]
            == row["public_pipeline"]["detection_count"]
            for row in rows
        ),
        "public_scenes_received": sum(
            row.get("public_pipeline", {}).get("scene_received", False) for row in rows
        ),
        "direct_adapter_landmark_hands_match": sum(
            item["coordinates_match_within_1e-6"]
            for row in rows for item in row["direct_to_adapter_landmarks"]
        ),
        "adapter_scene_landmark_hands_match": sum(
            item["coordinates_match_within_1e-6"]
            for row in rows for item in row.get("public_pipeline", {}).get(
                "adapter_to_scene_landmarks", ()
            )
        ),
        "image_summary": _image_summary(rows),
        "callbacks": callbacks,
        "callback_errors": list(callback_errors),
        "dropped_events": dropped_events,
        "capture_error": capture_error,
        "camera_released": capture_info.get("camera_released", True),
        "frames_written": 0,
        "frames_with_collision_adjustment": timestamp_summary["frames_with_collision_adjustment"],
        "max_timestamp_adjustment_ms": timestamp_summary["max_timestamp_adjustment_ms"],
    }
    _emit({"type": "pipeline_summary", "source": args.source, **counts})
    return 1 if capture_error or callback_errors or dropped_events else 0


if __name__ == "__main__":
    raise SystemExit(main())

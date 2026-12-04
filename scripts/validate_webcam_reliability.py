"""Collect bounded, in-memory diagnostics for UVL webcam or local-video hand inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np

import universal_vision as uv
from universal_vision.perception.adapters.mediapipe_tasks import MediaPipeHandLandmarker
from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.sources import OpenCVCameraSource, VideoFileSource


_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL = _ROOT / "models" / "hand_landmarker.task"
_DEFAULT_VIDEO = _ROOT / "data" / "videos" / "hand_gestures.mp4"
_MAX_SECONDS = 10.0


def _json(record: dict[str, Any]) -> None:
    def safe(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: safe(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [safe(item) for item in value]
        return value

    print(json.dumps(safe(record), sort_keys=True, allow_nan=False), flush=True)


def _finite_capture_value(capture, prop: int) -> float | None:
    value = float(capture.get(prop))
    return value if math.isfinite(value) else None


class _MeasuredSource:
    def initialize(self) -> None:
        super().initialize()
        import cv2

        self._cv2 = cv2
        capture = self._capture
        self.capture_info = {
            "type": "source_open",
            "source": self._source_name,
            "width_property": _finite_capture_value(capture, cv2.CAP_PROP_FRAME_WIDTH),
            "height_property": _finite_capture_value(capture, cv2.CAP_PROP_FRAME_HEIGHT),
            "fps_property": _finite_capture_value(capture, cv2.CAP_PROP_FPS),
            "frame_count_property": _finite_capture_value(capture, cv2.CAP_PROP_FRAME_COUNT),
            "exposure_property": _finite_capture_value(capture, cv2.CAP_PROP_EXPOSURE),
            "focus_property": _finite_capture_value(capture, cv2.CAP_PROP_FOCUS),
            "autofocus_property": _finite_capture_value(capture, cv2.CAP_PROP_AUTOFOCUS),
            "auto_exposure_property": _finite_capture_value(capture, cv2.CAP_PROP_AUTO_EXPOSURE),
            "backend": capture.getBackendName() if hasattr(capture, "getBackendName") else None,
            "orientation_or_mirroring": "no transform applied by UVL source",
        }
        _json(self.capture_info)

    def read(self) -> Frame | None:
        started = time.perf_counter()
        try:
            frame = super().read()
        except Exception as exc:
            self.read_errors += 1
            _json({"type": "source_read_error", "source": self._source_name,
                   "error_type": type(exc).__name__, "error": str(exc)})
            raise
        if frame is None:
            _json({"type": "source_eof", "source": self._source_name})
            return None

        image = np.asarray(frame.image)
        pixel_values = image
        if frame.color_space == "BGR":
            gray = self._cv2.cvtColor(image, self._cv2.COLOR_BGR2GRAY)
        elif frame.color_space == "RGB":
            gray = self._cv2.cvtColor(image, self._cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        thumbnail = self._cv2.resize(gray, (64, 48), interpolation=self._cv2.INTER_AREA)
        thumbnail_values = thumbnail.astype(np.float32)
        frame_delta = (float(np.abs(thumbnail_values - self._previous_thumbnail).mean())
                       if self._previous_thumbnail is not None
                       and thumbnail_values.shape == self._previous_thumbnail.shape else None)
        self._previous_thumbnail = thumbnail_values.copy()
        blur_focus_score = float(self._cv2.Laplacian(thumbnail, self._cv2.CV_64F).var())
        timestamp_interval = (frame.timestamp - self._previous_timestamp
                              if self._previous_timestamp is not None else None)
        completed_at = time.perf_counter()
        read_interval = ((completed_at - self._previous_read_completed) * 1000
                         if self._previous_read_completed is not None else None)
        self._previous_timestamp = frame.timestamp
        self._previous_read_completed = completed_at
        self.latest_metrics = {
            "frame_id": frame.frame_id,
            "timestamp": frame.timestamp,
            "source_timestamp_interval_ms": (
                timestamp_interval * 1000 if timestamp_interval is not None else None
            ),
            "read_completion_interval_ms": read_interval,
            "read_call_ms": (completed_at - started) * 1000,
            "width": frame.width,
            "height": frame.height,
            "shape": list(image.shape),
            "dtype": str(image.dtype),
            "channels": 1 if image.ndim == 2 else image.shape[2],
            "color_space": frame.color_space,
            "mean_intensity": float(pixel_values.mean()),
            "intensity_stddev": float(pixel_values.std()),
            "intensity_min": float(pixel_values.min()),
            "intensity_max": float(pixel_values.max()),
            "mean_absolute_frame_delta": frame_delta,
            "blur_focus_score": blur_focus_score,
            "blur_focus_indicator": {
                "metric": "variance_of_laplacian_on_64x48_grayscale",
                "score": blur_focus_score,
                "interpretation": "relative sharpness indicator; no absolute threshold",
            },
        }
        self.frame_metrics.append(self.latest_metrics)
        return frame

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._previous_timestamp: float | None = None
        self._previous_read_completed: float | None = None
        self.latest_metrics: dict[str, Any] = {}
        self.frame_metrics: list[dict[str, Any]] = []
        self.capture_info: dict[str, Any] = {}
        self._previous_thumbnail: np.ndarray | None = None
        self.read_errors = 0


class _MeasuredCamera(_MeasuredSource, OpenCVCameraSource):
    _source_name = "camera"


class _MeasuredVideo(_MeasuredSource, VideoFileSource):
    _source_name = "video"

    def __init__(self, path: Path, *, simulate_camera_timestamps: bool = False) -> None:
        self._timestamp_offset = time.monotonic() if simulate_camera_timestamps else 0.0
        super().__init__(path)

    def _timestamp(self) -> float:
        return super()._timestamp() + self._timestamp_offset


class _TimedHandLandmarker(MediaPipeHandLandmarker):
    def __init__(self, model_path: Path, source: _MeasuredSource) -> None:
        super().__init__(model_path, max_entities=4, confidence_threshold=0.5, delegate="CPU")
        self._measured_source = source
        self.inference_times_ms: list[float] = []
        self.positive_frames = 0
        self.hand_observations = 0
        self.inference_errors = 0
        self.bounding_box_areas: list[float] = []

    def initialize(self) -> None:
        started = time.perf_counter()
        try:
            super().initialize()
        except Exception as exc:
            _json({"type": "model_initialization_error", "model_path": str(self.model_path),
                   "error_type": type(exc).__name__, "error": str(exc)})
            raise
        _json({
            "type": "model_initialized",
            "model_path": str(self.model_path),
            "model_size_bytes": self.model_path.stat().st_size,
            "model_sha256": _sha256(self.model_path),
            "running_mode": "VIDEO",
            "delegate": self.delegate,
            "max_hands": self.max_entities,
            "min_hand_detection_confidence": self.confidence_threshold,
            "min_hand_presence_confidence": self.confidence_threshold,
            "min_tracking_confidence": self.confidence_threshold,
            "initialization_ms": (time.perf_counter() - started) * 1000,
        })

    def process_frame(self, frame: Frame):
        started = time.perf_counter()
        try:
            batch = super().process_frame(frame)
        except Exception as exc:
            self.inference_errors += 1
            _json({"type": "inference_error", "frame_id": frame.frame_id,
                   "timestamp": frame.timestamp, "error_type": type(exc).__name__,
                   "error": str(exc), "frame": self._measured_source.latest_metrics})
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        self.inference_times_ms.append(elapsed_ms)
        self.positive_frames += bool(batch.detections)
        self.hand_observations += len(batch.detections)
        self.bounding_box_areas.extend(
            ((detection.bounding_box.x_max - detection.bounding_box.x_min)
             * (detection.bounding_box.y_max - detection.bounding_box.y_min))
            for detection in batch.detections if detection.bounding_box is not None
        )
        validations = []
        for detection in batch.detections:
            coords_valid = all(
                math.isfinite(point.x) and math.isfinite(point.y)
                and 0.0 <= point.x <= 1.0 and 0.0 <= point.y <= 1.0
                and (point.z is None or math.isfinite(point.z))
                for point in detection.landmarks
            )
            handedness_score = detection.attributes.get("handedness_confidence")
            validations.append({
                "landmark_count": len(detection.landmarks),
                "topology": detection.landmark_topology,
                "coordinates_finite_and_normalized": coords_valid,
                "detection_confidence": detection.confidence,
                "handedness_confidence": handedness_score,
                "handedness_confidence_valid": (
                    handedness_score is None or
                    (math.isfinite(handedness_score) and 0.0 <= handedness_score <= 1.0)
                ),
                "bounding_box": detection.bounding_box.model_dump() if detection.bounding_box else None,
                "bounding_box_area_fraction": (
                    (detection.bounding_box.x_max - detection.bounding_box.x_min)
                    * (detection.bounding_box.y_max - detection.bounding_box.y_min)
                    if detection.bounding_box is not None else None
                ),
            })
        _json({
            "type": "inference",
            "frame_id": frame.frame_id,
            "timestamp": frame.timestamp,
            "inference_ms": elapsed_ms,
            "detection_count": len(batch.detections),
            "detections": validations,
            "frame": self._measured_source.latest_metrics,
        })
        return batch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model:
        for chunk in iter(lambda: model.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("camera", "video"), default="camera")
    parser.add_argument("--camera", type=int, default=0, help="camera index for --source camera")
    parser.add_argument("--video", type=Path, default=_DEFAULT_VIDEO, help="local video for --source video")
    parser.add_argument("--simulate-camera-timestamps", action="store_true",
                        help="offset video timestamps to camera-like monotonic time for diagnosis")
    parser.add_argument("--model", type=Path, default=_DEFAULT_MODEL, help="existing local Hand Landmarker model")
    parser.add_argument("--duration", type=float, default=_MAX_SECONDS,
                        help="bounded run duration in seconds (maximum 10)")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("--camera must be a non-negative integer")
    if not math.isfinite(args.duration) or not 0 < args.duration <= _MAX_SECONDS:
        parser.error("--duration must be greater than 0 and at most 10 seconds")
    args.model = args.model.resolve()
    if not args.model.is_file():
        parser.error(f"Hand Landmarker model does not exist: {args.model}")
    if args.source == "video":
        args.video = args.video.resolve()
        if not args.video.is_file():
            parser.error(f"Video does not exist: {args.video}")
    return args


def main() -> int:
    args = _arguments()
    source = (_MeasuredCamera(args.camera) if args.source == "camera"
              else _MeasuredVideo(args.video, simulate_camera_timestamps=args.simulate_camera_timestamps))
    detector = _TimedHandLandmarker(args.model, source)
    manager = PerceptionManager()
    manager.register(detector)
    rule = {
        "rule_id": "hand_presence_diagnostic",
        "event_name": "hand_detected",
        "condition": {"kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand"},
    }
    try:
        vision = uv.create(rule=rule, source=source, manager=manager)
    except uv.VisionError as exc:
        print(f"Could not configure UVL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    counts = {"frames": 0, "positive_frames": 0, "hands": 0, "callbacks": 0,
              "landmarks_valid": True, "first_detection": None}

    def on_scene(scene: uv.SceneState) -> None:
        counts["frames"] += 1
        entity_types = {entity.entity_id: entity.entity_type for entity in scene.entities}
        observations = [item for item in scene.observations
                        if entity_types.get(item.entity_id) == uv.EntityType.HAND]
        if observations:
            counts["positive_frames"] += 1
            counts["hands"] += len(observations)
            for item in observations:
                valid = (len(item.landmarks) == 21 and item.landmark_topology == "hand_21"
                         and all(math.isfinite(point.x) and math.isfinite(point.y)
                                 and 0 <= point.x <= 1 and 0 <= point.y <= 1
                                 for point in item.landmarks))
                counts["landmarks_valid"] &= valid
                if counts["first_detection"] is None:
                    counts["first_detection"] = {
                        "frame_id": scene.frame_id,
                        "timestamp": scene.timestamp,
                        "entity_id": item.entity_id,
                        "landmark_count": len(item.landmarks),
                        "topology": item.landmark_topology,
                        "detection_confidence": item.confidence,
                        "handedness_confidence": item.attributes.get("handedness_confidence"),
                    }

    def on_event(event) -> None:
        counts["callbacks"] += 1
        _json({"type": "callback", "name": event.name, "timestamp": event.timestamp,
               "entity_ids": event.entity_ids, "rule_id": event.data.get("rule_id")})

    def mean(key: str) -> float | None:
        values = [sample[key] for sample in source.frame_metrics if sample.get(key) is not None]
        return sum(values) / len(values) if values else None

    def interval_range(key: str) -> dict[str, float | None]:
        values = [sample[key] for sample in source.frame_metrics if sample.get(key) is not None]
        return {"min": min(values), "mean": sum(values) / len(values), "max": max(values)} if values else {
            "min": None, "mean": None, "max": None,
        }

    vision.on("hand_detected", on_event)
    _json({"type": "session_start", "source": args.source, "camera_index": args.camera if args.source == "camera" else None,
           "video": str(args.video) if args.source == "video" else None,
           "simulate_camera_timestamps": args.simulate_camera_timestamps,
           "duration_limit_seconds": args.duration})
    session_started = time.perf_counter()
    timer = threading.Timer(args.duration, vision.stop)
    timer.daemon = True
    timer.start()
    error: str | None = None
    try:
        processed = vision.preview(
            window_name="UVL Webcam Reliability Diagnostics",
            show_hand_features=True,
            on_scene=on_scene,
        )
    except KeyboardInterrupt:
        processed = counts["frames"]
        error = "interrupted"
    except uv.VisionError as exc:
        processed = counts["frames"]
        error = f"{type(exc).__name__}: {exc}"
    finally:
        timer.cancel()
        try:
            vision.stop()
        except uv.VisionError as exc:
            error = f"{error}; cleanup: {type(exc).__name__}: {exc}" if error else f"cleanup: {exc}"
    wall_elapsed = time.perf_counter() - session_started
    if processed == 0 and error is None:
        error = "No frames were processed before the session stopped"
    inference_times = detector.inference_times_ms
    ordered_latencies = sorted(inference_times)
    latency_percentile_95 = (ordered_latencies[math.ceil(.95 * len(ordered_latencies)) - 1]
                              if ordered_latencies else None)
    frame_timestamps = [sample["timestamp"] for sample in source.frame_metrics]
    observed_fps = ((len(frame_timestamps) - 1) / (frame_timestamps[-1] - frame_timestamps[0])
                    if len(frame_timestamps) > 1 and frame_timestamps[-1] > frame_timestamps[0]
                    else None)
    source_samples = source.frame_metrics
    frame_deltas = [sample["mean_absolute_frame_delta"] for sample in source_samples
                    if sample["mean_absolute_frame_delta"] is not None]
    _json({
        "type": "session_summary",
        "source": args.source,
        "capture_properties": source.capture_info,
        "frames_read": len(source_samples),
        "read_errors": source.read_errors,
        "inference_errors": detector.inference_errors,
        "frames_processed": processed,
        "wall_runtime_seconds": wall_elapsed,
        "wall_processing_fps": processed / wall_elapsed if wall_elapsed > 0 else None,
        "frames_with_hands": counts["positive_frames"],
        "empty_frames": counts["frames"] - counts["positive_frames"],
        "hand_observations": counts["hands"],
        "callbacks": counts["callbacks"],
        "model_output_positive_frames": detector.positive_frames,
        "model_output_hand_observations": detector.hand_observations,
        "all_standardized_landmarks_valid": counts["landmarks_valid"],
        "first_detection": counts["first_detection"],
        "bounding_box_area_fraction": {
            "min": min(detector.bounding_box_areas) if detector.bounding_box_areas else None,
            "mean": (sum(detector.bounding_box_areas) / len(detector.bounding_box_areas)
                     if detector.bounding_box_areas else None),
            "max": max(detector.bounding_box_areas) if detector.bounding_box_areas else None,
        },
        "dimensions_seen": sorted({(sample["width"], sample["height"]) for sample in source_samples}),
        "channel_counts_seen": sorted({sample["channels"] for sample in source_samples}),
        "color_spaces_seen": sorted({sample["color_space"] for sample in source_samples}),
        "dtypes_seen": sorted({sample["dtype"] for sample in source_samples}),
        "mean_frame_intensity": mean("mean_intensity"),
        "mean_frame_contrast_stddev": mean("intensity_stddev"),
        "mean_absolute_frame_delta": mean("mean_absolute_frame_delta"),
        "frame_delta_min": min(frame_deltas) if frame_deltas else None,
        "frame_delta_max": max(frame_deltas) if frame_deltas else None,
        "zero_thumbnail_delta_intervals": sum(value == 0.0 for value in frame_deltas),
        "blur_focus_score_mean": mean("blur_focus_score"),
        "source_timestamp_interval_ms": interval_range("source_timestamp_interval_ms"),
        "read_completion_interval_ms": interval_range("read_completion_interval_ms"),
        "timestamp_derived_fps": observed_fps,
        "inference_ms": {
            "mean": sum(inference_times) / len(inference_times) if inference_times else None,
            "p95": latency_percentile_95,
            "max": max(inference_times) if inference_times else None,
        },
        "error": error,
    })
    return 1 if error and error != "interrupted" else 0


if __name__ == "__main__":
    raise SystemExit(main())

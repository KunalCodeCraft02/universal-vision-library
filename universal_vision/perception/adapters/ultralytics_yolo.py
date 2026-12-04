"""Optional Ultralytics YOLO object detection backend.

The Ultralytics package is imported only during backend initialization. Model
weights must be supplied as an existing local file; this adapter never resolves
model aliases or asks Ultralytics to download a checkpoint.
"""

from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from universal_vision.config import UltralyticsBackendConfig
from universal_vision.core.exceptions import PerceptionError
from universal_vision.perception.frames import Frame
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities
from universal_vision.scene.entities import EntityType
from universal_vision.scene.observations import BoundingBox


def ultralytics_capabilities(config: UltralyticsBackendConfig) -> DetectorCapabilities:
    features = {
        "objects.entities", "objects.classification", "objects.confidence", "objects.bounding_box",
    }
    if config.tracking_enabled:
        features.add("objects.tracking")
    return DetectorCapabilities(
        entity_types=frozenset({EntityType.OBJECT}),
        landmarks=False,
        bounding_boxes=True,
        classifications=True,
        cpu_supported=True,
        features=frozenset(features),
    )


class UltralyticsYOLOBackend:
    """YOLO object detection, with optional per-stream native tracking."""

    name = "ultralytics_yolo_object_detector"
    provider = "ultralytics"
    provider_version = "8.4.220"

    def __init__(self, config: UltralyticsBackendConfig, *,
                 model_factory: Callable[[str], object] | None = None) -> None:
        self.config = config
        self._model_factory = model_factory
        self._model: object | None = None
        self._stream_models: dict[str, object] = {}
        self._stream_generations: dict[str, int] = {}
        self._closed = False
        self._initialized = False

    def get_capabilities(self) -> DetectorCapabilities:
        return ultralytics_capabilities(self.config)

    def initialize(self) -> None:
        if self._model is not None:
            return
        path = self.config.model_path
        if not path.is_file():
            raise PerceptionError(f"Ultralytics model file not found: {path}")
        if path.suffix.casefold() != ".pt":
            raise PerceptionError("Ultralytics YOLO requires an explicit local .pt checkpoint")
        if self.config.sha256 is not None:
            digest = _file_sha256(path)
            if digest.casefold() != self.config.sha256.casefold():
                raise PerceptionError(f"Ultralytics model SHA-256 mismatch for {path}")
        try:
            self._model = self._new_model()
            self._initialized = True
            self._closed = False
        except ImportError as exc:
            raise PerceptionError(
                "Ultralytics is an optional dependency; install it with "
                "`pip install 'universal-vision-library[yolo]'` in the selected environment"
            ) from exc
        except PerceptionError:
            raise
        except Exception as exc:
            raise PerceptionError(f"Could not initialize Ultralytics model {path}: {exc}") from exc

    def detect(self, frame: Frame) -> DetectionBatch:
        return self.process_frame(frame)

    def process_frame(self, frame: Frame) -> DetectionBatch:
        if not self._initialized or self._closed:
            raise PerceptionError("Ultralytics backend is not initialized")
        stream_id = frame.stream_id or (frame.source if frame.source != "unknown" else "default")
        try:
            model = self._model_for_stream(stream_id) if self.config.tracking_enabled else self._model
            options: dict[str, Any] = {
                "conf": self.config.confidence_threshold,
                "iou": self.config.iou_threshold,
                "imgsz": self.config.image_size,
                "device": self.config.device,
                "classes": list(self.config.class_filter) if self.config.class_filter is not None else None,
                "verbose": False,
            }
            if self.config.tracking_enabled:
                results = model.track(
                    frame.image, persist=True, tracker=self.config.tracker_configuration, **options
                )
            else:
                results = model.predict(frame.image, **options)
            return DetectionBatch(self._convert_results(results, frame, stream_id))
        except PerceptionError:
            raise
        except Exception as exc:
            raise PerceptionError(f"Ultralytics inference failed for frame {frame.frame_id!r}: {exc}") from exc

    def _model_for_stream(self, stream_id: str) -> object:
        model = self._stream_models.get(stream_id)
        if model is None:
            if not self._stream_models:
                model = self._model
            if model is None:
                model = self._new_model()
            self._stream_models[stream_id] = model
        return model

    def _new_model(self) -> object:
        factory = self._model_factory
        if factory is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError("Optional Ultralytics runtime is unavailable") from exc
            factory = YOLO
            self._model_factory = factory
        model = factory(str(self.config.model_path))
        task = getattr(model, "task", None)
        if task != "detect":
            raise PerceptionError(
                f"Ultralytics checkpoint must be an object-detection model (reported task={task!r})"
            )
        return model

    def _convert_results(self, results: object, frame: Frame, stream_id: str) -> tuple[Detection, ...]:
        if results is None:
            return ()
        if not isinstance(results, (list, tuple)):
            results = (results,)
        if not results:
            return ()
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return ()
        coords = _tolist(getattr(boxes, "xyxyn", None))
        classes = _tolist(getattr(boxes, "cls", None))
        confidences = _tolist(getattr(boxes, "conf", None))
        native_ids = _tolist(getattr(boxes, "id", None))
        if coords is None or classes is None or confidences is None:
            raise PerceptionError("Ultralytics result is missing normalized boxes, classes, or confidences")
        if not (len(coords) == len(classes) == len(confidences)):
            raise PerceptionError("Ultralytics result fields have inconsistent detection counts")
        if native_ids is not None and len(native_ids) != len(coords):
            raise PerceptionError("Ultralytics native tracking IDs have an inconsistent detection count")
        names = getattr(result, "names", getattr(self._model, "names", None))
        converted: list[Detection] = []
        for index, (xyxy, class_value, confidence_value) in enumerate(zip(coords, classes, confidences)):
            if len(xyxy) != 4:
                raise PerceptionError("Ultralytics normalized box must contain four coordinates")
            try:
                coordinates = tuple(float(value) for value in xyxy)
                confidence = float(confidence_value)
                class_float = float(class_value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise PerceptionError("Ultralytics returned a non-numeric detection field") from exc
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in coordinates):
                raise PerceptionError("Ultralytics normalized box coordinates must be finite and in [0, 1]")
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise PerceptionError("Ultralytics confidence must be finite and in [0, 1]")
            if not math.isfinite(class_float) or not class_float.is_integer() or class_float < 0:
                raise PerceptionError("Ultralytics class ID must be a non-negative integer")
            class_id = int(class_float)
            if self.config.class_filter is not None and class_id not in self.config.class_filter:
                continue
            label = _class_name(names, class_id)
            try:
                box = BoundingBox(x_min=coordinates[0], y_min=coordinates[1],
                                  x_max=coordinates[2], y_max=coordinates[3])
            except ValueError as exc:
                raise PerceptionError(f"Ultralytics returned an invalid normalized bounding box: {exc}") from exc
            attrs: dict[str, Any] = {
                "provider": self.provider,
                "provider_version": self.provider_version,
                "model_name": self.config.model_path.stem,
                "source_identifier": str(self.config.model_path),
                "device": self.config.device,
                "class_id": class_id,
                "frame_id": frame.frame_id,
                "frame_timestamp": frame.timestamp,
                "frame_source": frame.source,
                "stream_id": stream_id,
            }
            native_track_id = None
            if native_ids is not None and native_ids[index] is not None:
                native_track_id = str(native_ids[index])
                attrs["native_tracking_id"] = native_track_id
            generation = self._stream_generations.get(stream_id, 0)
            tracking_id = (f"{self.provider}:{quote(stream_id, safe='')}:{generation}:{native_track_id}"
                           if self.config.tracking_enabled and native_track_id is not None else None)
            if self.config.tracking_enabled:
                attrs["stream_generation"] = generation
            converted.append(Detection(
                entity_type=EntityType.OBJECT,
                label=label,
                confidence=confidence,
                bounding_box=box,
                attributes=attrs,
                source=self.name,
                tracking_id=tracking_id,
                tracking_policy="native" if self.config.tracking_enabled else "none",
            ))
        return tuple(converted)

    def reset_stream(self, stream_id: str) -> None:
        """Discard one stream's tracker/model state; next use starts a fresh tracker."""
        if not stream_id:
            raise ValueError("stream_id must not be empty")
        self._stream_generations[stream_id] = self._stream_generations.get(stream_id, 0) + 1
        model = self._stream_models.pop(stream_id, None)
        if model is self._model:
            _release_model(model)
            self._model = None
        elif model is not None:
            _release_model(model)

    def close(self) -> None:
        if self._closed:
            return
        models = {id(model): model for model in self._stream_models.values()}
        if self._model is not None:
            models[id(self._model)] = self._model
        for model in models.values():
            _release_model(model)
        self._stream_models.clear()
        self._stream_generations.clear()
        self._model = None
        self._initialized = False
        self._closed = True


def _tolist(value: object) -> list | None:
    if value is None:
        return None
    for method in ("detach", "cpu"):
        convert = getattr(value, method, None)
        if callable(convert):
            value = convert()
    convert = getattr(value, "tolist", None)
    value = convert() if callable(convert) else value
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        return [value]
    return list(value)


def _class_name(names: object, class_id: int) -> str:
    try:
        value = names[class_id]  # type: ignore[index]
    except (KeyError, IndexError, TypeError):
        raise PerceptionError(f"Ultralytics result has no class label for class ID {class_id}") from None
    if not isinstance(value, str) or not value:
        raise PerceptionError(f"Ultralytics class label for class ID {class_id} is invalid")
    return value


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_model(model: object) -> None:
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        close = getattr(predictor, "close", None)
        if callable(close):
            close()
        try:
            model.predictor = None
        except Exception:
            pass
    network = getattr(model, "model", None)
    cpu = getattr(network, "cpu", None)
    if callable(cpu):
        cpu()

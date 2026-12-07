"""Evaluate the existing UVL hand detector against human-labelled frames."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from universal_vision.perception.frames import Frame
from universal_vision.perception.sources import VideoFileSource


_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MANIFEST = _ROOT / "data" / "hand_detection_benchmark" / "manifest.json"
_DEFAULT_ANNOTATIONS = _ROOT / "data" / "hand_detection_benchmark" / "annotations.local.json"
_DEFAULT_MODEL = _ROOT / "models" / "hand_landmarker.task"
_DEFAULT_RESULTS = _ROOT / "data" / "hand_detection_benchmark" / "results.json"
_DEFAULT_REPORT = _ROOT / "docs" / "PHASE11_3_HAND_DETECTION_ACCURACY_REPORT.md"
_SCHEMA_VERSION = "1.0.0"
_COORDINATE_SYSTEM = "normalized_image_xy_0_to_1"
_POSES = {"open_palm", "fist", "peace", "pointing", "other", "unknown"}
_CONDITION_FIELDS = ("lighting", "distance", "orientation", "occlusion", "blur", "visibility")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VideoRecord(StrictModel):
    video_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0)
    duration_seconds: float = Field(gt=0)
    fps: float = Field(gt=0)
    frame_count: int = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source: str = Field(min_length=1)
    license: str = Field(min_length=1)
    license_url: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    split: Literal["development", "validation", "test"]


class VideoManifest(StrictModel):
    schema_version: Literal["1.0.0"]
    split_seed: int
    split_method: str = Field(min_length=1)
    annotation_license: str | None
    videos: list[VideoRecord]
    excluded_inventory: list[dict[str, Any]]
    model_inventory: list[dict[str, Any]]

    @model_validator(mode="after")
    def validate_video_groups(self):
        ids = [video.video_id for video in self.videos]
        if len(ids) != len(set(ids)):
            raise ValueError("Manifest contains duplicate video_id values")
        hashes = [video.sha256 for video in self.videos]
        if len(hashes) != len(set(hashes)):
            raise ValueError("Identical video content must not be counted more than once")
        split_by_session: dict[str, set[str]] = defaultdict(set)
        for video in self.videos:
            split_by_session[video.session_id].add(video.split)
        leaked = sorted(session for session, splits in split_by_session.items() if len(splits) > 1)
        if leaked:
            raise ValueError(f"Recording sessions appear in multiple splits: {', '.join(leaked)}")
        return self


class LandmarkPoint(StrictModel):
    index: int = Field(ge=0, le=20)
    x: float | None = Field(default=None, ge=0.0, le=1.0)
    y: float | None = Field(default=None, ge=0.0, le=1.0)
    visible: bool
    coordinate_valid: bool

    @model_validator(mode="after")
    def validate_coordinate_state(self):
        if self.coordinate_valid and (self.x is None or self.y is None):
            raise ValueError("A valid landmark coordinate requires both x and y")
        if not self.coordinate_valid and (self.x is not None or self.y is not None):
            raise ValueError("Invalid landmark coordinates must use null x and y")
        return self


class HandLandmarks(StrictModel):
    hand_index: int = Field(ge=0)
    topology: Literal["mediapipe_hand_21"] = "mediapipe_hand_21"
    points: list[LandmarkPoint] = Field(min_length=21, max_length=21)

    @model_validator(mode="after")
    def validate_topology(self):
        if [point.index for point in self.points] != list(range(21)):
            raise ValueError("Landmark indices must contain the ordered 21-point hand topology")
        return self


class FrameAnnotation(StrictModel):
    video_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    hand_presence: Literal["present", "absent", "ambiguous"]
    hand_count: int | None = Field(default=None, ge=0)
    visibility: Literal["clear", "partial", "barely_visible", "not_applicable", "unknown"]
    lighting: Literal["normal", "dim", "backlit", "uneven", "not_applicable", "unknown"]
    occlusion: Literal["none", "partial", "heavy", "not_applicable", "unknown"]
    orientation: Literal[
        "palm_to_camera", "back_to_camera", "side", "rotated", "not_applicable", "unknown"
    ]
    distance: Literal["close", "medium", "far", "not_applicable", "unknown"]
    blur: Literal["none", "motion", "defocus", "not_applicable", "unknown"]
    hand_poses: list[Literal["open_palm", "fist", "peace", "pointing", "other", "unknown"]]
    hands: list[HandLandmarks]

    @model_validator(mode="after")
    def validate_presence_and_hands(self):
        if self.hand_presence == "present" and (self.hand_count is None or self.hand_count < 1):
            raise ValueError("Present frames require hand_count >= 1")
        if self.hand_presence == "absent" and self.hand_count != 0:
            raise ValueError("Absent frames require hand_count == 0")
        if self.hand_presence == "ambiguous" and self.hand_count is not None:
            raise ValueError("Ambiguous frames must not assert a hand_count")
        if self.hand_presence != "present" and self.hands:
            raise ValueError("Landmarks may only be attached to frames labelled present")
        if self.hand_count is not None and any(hand.hand_index >= self.hand_count for hand in self.hands):
            raise ValueError("Landmark hand_index must be less than hand_count")
        if len({hand.hand_index for hand in self.hands}) != len(self.hands):
            raise ValueError("A frame cannot contain duplicate landmark hand_index values")
        if self.hand_presence == "present" and not self.hand_poses:
            raise ValueError("Present frames require at least one hand pose label")
        return self


class AnnotationDocument(StrictModel):
    schema_version: Literal["1.0.0"]
    coordinate_system: Literal["normalized_image_xy_0_to_1"]
    annotations: list[FrameAnnotation]

    @model_validator(mode="after")
    def validate_unique_frames(self):
        references = [(item.video_id, item.frame_index) for item in self.annotations]
        if len(references) != len(set(references)):
            raise ValueError("Duplicate video_id/frame_index annotation reference")
        return self


def load_manifest(path: Path) -> VideoManifest:
    try:
        return VideoManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read dataset manifest {path}: {exc}") from exc


def load_annotations(path: Path) -> AnnotationDocument:
    try:
        return AnnotationDocument.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read annotation document {path}: {exc}") from exc


def validate_annotation_references(manifest: VideoManifest, document: AnnotationDocument) -> None:
    videos = {video.video_id: video for video in manifest.videos}
    for annotation in document.annotations:
        video = videos.get(annotation.video_id)
        if video is None:
            raise ValueError(f"Annotation references unknown video_id {annotation.video_id!r}")
        if annotation.frame_index >= video.frame_count:
            raise ValueError(
                f"Annotation frame {annotation.frame_index} is outside video {annotation.video_id!r}"
            )
        expected_ms = round(annotation.frame_index * 1000 / video.fps)
        if abs(annotation.timestamp_ms - expected_ms) > 2:
            raise ValueError(
                f"Annotation timestamp for {annotation.video_id!r} frame "
                f"{annotation.frame_index} does not match the manifest frame rate"
            )


def confusion_metrics(annotations: list[FrameAnnotation],
                      predictions: dict[tuple[str, int], int]) -> dict[str, Any]:
    tp = fp = fn = tn = ambiguous = 0
    for annotation in annotations:
        if annotation.hand_presence == "ambiguous":
            ambiguous += 1
            continue
        detected = predictions.get((annotation.video_id, annotation.frame_index), 0) > 0
        if annotation.hand_presence == "present":
            if detected:
                tp += 1
            else:
                fn += 1
        elif detected:
            fp += 1
        else:
            tn += 1
    evaluated = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if tp + fn == 0:
        f1 = None
    elif tp == 0:
        f1 = 0.0
    elif precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "ambiguous_excluded": ambiguous,
        "evaluable_frames": evaluated,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "frame_detection_rate": (tp + fp) / evaluated if evaluated else None,
        "false_positives_per_frame": fp / evaluated if evaluated else None,
    }


def condition_metrics(annotations: list[FrameAnnotation],
                      predictions: dict[tuple[str, int], int]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in _CONDITION_FIELDS:
        grouped: dict[str, list[FrameAnnotation]] = defaultdict(list)
        for annotation in annotations:
            grouped[getattr(annotation, field)].append(annotation)
        result[field] = {
            value: {"frame_count": len(group), **confusion_metrics(group, predictions)}
            for value, group in sorted(grouped.items())
        }
    pose_groups: dict[str, list[FrameAnnotation]] = defaultdict(list)
    for annotation in annotations:
        if annotation.hand_presence != "ambiguous":
            for pose in set(annotation.hand_poses or ["none"]):
                pose_groups[pose].append(annotation)
    result["hand_pose"] = {
        pose: {"frame_count": len(group), **confusion_metrics(group, predictions)}
        for pose, group in sorted(pose_groups.items())
    }
    return result


def _valid_points(hand: HandLandmarks) -> list[LandmarkPoint]:
    return [point for point in hand.points if point.coordinate_valid and point.x is not None
            and point.y is not None]


def _point_center(points: list[LandmarkPoint]) -> tuple[float, float]:
    return (statistics.mean(point.x for point in points if point.x is not None),
            statistics.mean(point.y for point in points if point.y is not None))


def _match_hands(ground_truth: list[HandLandmarks],
                 predicted: list[list[tuple[float, float]]]) -> list[tuple[int, int]]:
    gt = [(index, _valid_points(hand)) for index, hand in enumerate(ground_truth)]
    gt = [(index, points) for index, points in gt if points]
    if not gt or not predicted:
        return []
    count = min(len(gt), len(predicted))
    best: tuple[float, tuple[tuple[int, int], ...]] | None = None
    for gt_indices in combinations(range(len(gt)), count):
        for pred_indices in combinations(range(len(predicted)), count):
            for pred_order in permutations(pred_indices):
                pairs = tuple(zip(gt_indices, pred_order))
                cost = sum(math.dist(_point_center(gt[g][1]), _xy_center(predicted[p]))
                           for g, p in pairs)
                candidate = (cost, pairs)
                if best is None or candidate < best:
                    best = candidate
    if best is None:
        return []
    return [(gt[gt_index][0], pred_index) for gt_index, pred_index in best[1]]


def _xy_center(points: list[tuple[float, float]]) -> tuple[float, float]:
    return (statistics.mean(point[0] for point in points),
            statistics.mean(point[1] for point in points))


def landmark_metrics(annotations: list[FrameAnnotation],
                     predictions: dict[tuple[str, int], list[list[tuple[float, float]]]]) -> dict[str, Any]:
    errors: dict[str, list[float]] = {"visible": [], "occluded": []}
    matched_hands = 0
    for annotation in annotations:
        if annotation.hand_presence != "present":
            continue
        predicted_hands = predictions.get((annotation.video_id, annotation.frame_index), [])
        for gt_index, pred_index in _match_hands(annotation.hands, predicted_hands):
            ground_truth = annotation.hands[gt_index]
            gt_points = _valid_points(ground_truth)
            if len(gt_points) < 2:
                continue
            xs = [point.x for point in gt_points if point.x is not None]
            ys = [point.y for point in gt_points if point.y is not None]
            scale = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            if scale <= 0:
                continue
            matched_hands += 1
            predicted_by_index = predictions[(annotation.video_id, annotation.frame_index)][pred_index]
            for point in ground_truth.points:
                if not point.coordinate_valid or point.x is None or point.y is None:
                    continue
                if point.index >= len(predicted_by_index):
                    continue
                pred_x, pred_y = predicted_by_index[point.index]
                group = "visible" if point.visible else "occluded"
                errors[group].append(math.dist((point.x, point.y), (pred_x, pred_y)) / scale)
    result: dict[str, Any] = {"reference_scale": "diagonal of the human-labelled hand landmark bounding box"}
    for group, values in errors.items():
        result[group] = {
            "landmark_count": len(values),
            "mean_normalized_error": statistics.mean(values) if values else None,
            "median_normalized_error": statistics.median(values) if values else None,
            "pck_at_0_05": sum(error <= 0.05 for error in values) / len(values) if values else None,
            "pck_at_0_10": sum(error <= 0.10 for error in values) / len(values) if values else None,
        }
    result["matched_hand_pairs"] = matched_hands
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _SelectedVideoSource(VideoFileSource):
    """Public Vision source that decodes the original video and yields only labelled frames."""

    def __init__(self, path: Path, video: VideoRecord, frame_indices: list[int]) -> None:
        super().__init__(path)
        self.video = video
        self.frame_indices = iter(sorted(set(frame_indices)))
        self._next_index = next(self.frame_indices, None)
        self._cursor = 0

    def read(self):
        while self._capture is not None and self._next_index is not None:
            frame = super().read()
            if frame is None:
                if self._cursor <= self._next_index:
                    raise RuntimeError(f"Could not decode annotated frame {self._next_index} from {self.path}")
                return None
            frame_index = self._cursor
            self._cursor += 1
            if frame_index != self._next_index:
                continue
            selected = self._next_index
            self._next_index = next(self.frame_indices, None)
            return Frame(
                image=frame.image,
                frame_id=f"frame-{selected:08d}",
                timestamp=selected / self.video.fps,
                color_space="BGR",
                source=str(self.path),
                stream_id=self.video.video_id,
            )
        return None


class _SceneRecordingManager:
    """Recording manager is defined at runtime to preserve the standard manager API."""

    def __new__(cls):
        from universal_vision.perception.manager import PerceptionManager

        class RecordingManager(PerceptionManager):
            def __init__(self):
                super().__init__()
                self.scenes = {}
                self.elapsed_ms = {}

            def process_frame(self, frame):
                started = time.perf_counter()
                scene = super().process_frame(frame)
                self.scenes[frame.frame_id] = scene
                self.elapsed_ms[frame.frame_id] = (time.perf_counter() - started) * 1000
                return scene

        return RecordingManager()


def _run_uvl_predictions(video_path: Path, video: VideoRecord, annotations: list[FrameAnnotation],
                         model_path: Path) -> tuple[dict[tuple[str, int], int],
                                                    dict[tuple[str, int], list[list[tuple[float, float]]]],
                                                    dict[tuple[str, int], float]]:
    import universal_vision as uv

    from universal_vision.perception.adapters.mediapipe_tasks import MediaPipeHandLandmarker
    from universal_vision.scene.entities import EntityType

    manager = _SceneRecordingManager()
    manager.register(MediaPipeHandLandmarker(model_path, max_entities=4,
                                             confidence_threshold=0.5, delegate="CPU"))
    indices = sorted({item.frame_index for item in annotations})
    source = _SelectedVideoSource(video_path, video, indices)
    rule = {
        "rule_id": "hand_benchmark_presence",
        "event_name": "hand_detected",
        "condition": {
            "kind": "CONDITION",
            "operator": "ENTITY_PRESENT",
            "entity_type": "hand",
        },
    }
    vision = uv.create(rule=rule, source=source, manager=manager)
    processed = vision.start(max_frames=len(indices))
    if processed != len(indices):
        raise RuntimeError(f"UVL processed {processed} of {len(indices)} annotated frames")
    counts: dict[tuple[str, int], int] = {}
    hands: dict[tuple[str, int], list[list[tuple[float, float]]]] = {}
    latencies: dict[tuple[str, int], float] = {}
    for annotation in annotations:
        frame_id = f"frame-{annotation.frame_index:08d}"
        scene = manager.scenes.get(frame_id)
        if scene is None:
            raise RuntimeError(f"UVL produced no SceneState for {annotation.video_id}:{frame_id}")
        entities = {entity.entity_id for entity in scene.entities
                    if entity.entity_type == EntityType.HAND}
        observations = [observation for observation in scene.observations
                        if observation.entity_id in entities and observation.landmarks]
        ref = (annotation.video_id, annotation.frame_index)
        counts[ref] = len(entities)
        hands[ref] = [[(float(point.x), float(point.y)) for point in observation.landmarks]
                      for observation in observations]
        latencies[ref] = manager.elapsed_ms[frame_id]
    return counts, hands, latencies


def evaluate(manifest: VideoManifest, document: AnnotationDocument, *,
             split: str, model_path: Path) -> dict[str, Any]:
    validate_annotation_references(manifest, document)
    videos = {video.video_id: video for video in manifest.videos}
    selected = [annotation for annotation in document.annotations
                if split == "all" or videos[annotation.video_id].split == split]
    evaluable_annotations = [item for item in selected if item.hand_presence != "ambiguous"]
    if not model_path.is_file():
        raise ValueError(f"Existing local MediaPipe hand model not found: {model_path}")
    model_hash = _sha256_file(model_path)
    import cv2
    import mediapipe as mp
    import pydantic
    import universal_vision as uv

    version_info = {
        "python": sys.version.split()[0],
        "universal_vision_library": uv.__version__,
        "opencv": cv2.__version__,
        "mediapipe": mp.__version__,
        "numpy": np.__version__,
        "pydantic": pydantic.__version__,
    }
    config = {
        "adapter": "MediaPipeHandLandmarker",
        "running_mode": "VIDEO",
        "delegate": "CPU",
        "max_hands": 4,
        "min_hand_detection_confidence": 0.5,
        "min_hand_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5,
    }
    predictions: dict[tuple[str, int], int] = {}
    landmark_predictions: dict[tuple[str, int], list[list[tuple[float, float]]]] = {}
    per_frame_ms: dict[tuple[str, int], float] = {}
    selected_videos = sorted({item.video_id for item in evaluable_annotations})
    for video_id in selected_videos:
        video = videos[video_id]
        video_path = (_ROOT / video.path).resolve()
        if not video_path.is_file():
            raise ValueError(f"Source video is unavailable: {video_path}")
        if _sha256_file(video_path) != video.sha256:
            raise ValueError(f"Source video hash differs from manifest: {video_path}")
        rows = [item for item in evaluable_annotations if item.video_id == video_id]
        counts, hands, elapsed = _run_uvl_predictions(video_path, video, rows, model_path)
        predictions.update(counts)
        landmark_predictions.update(hands)
        per_frame_ms.update(elapsed)
    for annotation in selected:
        if annotation.hand_presence == "ambiguous":
            predictions[(annotation.video_id, annotation.frame_index)] = 0
            landmark_predictions[(annotation.video_id, annotation.frame_index)] = []
    dataset_counts = {}
    for split_name in ("development", "validation", "test"):
        split_annotations = [
            item for item in document.annotations if videos[item.video_id].split == split_name
        ]
        dataset_counts[split_name] = {
            "videos": len({video.video_id for video in manifest.videos if video.split == split_name}),
            "frames": len(split_annotations),
            "ambiguous": sum(item.hand_presence == "ambiguous" for item in split_annotations),
        }
    dataset_status = (
        "PARTIAL" if any(dataset_counts[name]["frames"] == 0
                         for name in ("development", "validation", "test"))
        else "MEASURED PILOT"
    )
    return {
        "schema_version": _SCHEMA_VERSION,
        "coordinate_system": _COORDINATE_SYSTEM,
        "status": dataset_status,
        "split": split,
        "dataset_annotation_counts": dataset_counts,
        "total_dataset_annotations": len(document.annotations),
        "dataset_split_seed": manifest.split_seed,
        "annotation_count": len(selected),
        "ambiguous_count": sum(item.hand_presence == "ambiguous" for item in selected),
        "video_ids": sorted({item.video_id for item in selected}),
        "video_sessions": sorted({videos[item.video_id].session_id for item in selected}),
        "runtime": version_info,
        "model": {
            "path": model_path.resolve().relative_to(_ROOT).as_posix()
            if model_path.resolve().is_relative_to(_ROOT) else model_path.name,
            "sha256": model_hash,
            "size_bytes": model_path.stat().st_size,
        },
        "configuration": config,
        "metrics": confusion_metrics(selected, predictions),
        "by_condition": condition_metrics(selected, predictions),
        "landmarks": landmark_metrics(selected, landmark_predictions),
        "inference_latency_ms_mean": statistics.mean(per_frame_ms.values()) if per_frame_ms else None,
        "failure_examples": [
            {"video_id": item.video_id, "frame_index": item.frame_index, "timestamp_ms": item.timestamp_ms,
             "kind": "false_negative" if item.hand_presence == "present" else "false_positive"}
            for item in selected
            if item.hand_presence != "ambiguous"
            and ((item.hand_presence == "present"
                  and predictions.get((item.video_id, item.frame_index), 0) == 0)
                 or (item.hand_presence == "absent"
                     and predictions.get((item.video_id, item.frame_index), 0) > 0))
        ][:20],
    }


def _fmt(value: Any) -> str:
    return "N/A" if value is None else f"{value:.4f}" if isinstance(value, float) else str(value)


def render_report(manifest: VideoManifest, result: dict[str, Any]) -> str:
    m = result["metrics"]
    split_counts = result["dataset_annotation_counts"]
    status = ("PARTIAL" if any(split_counts[name]["frames"] == 0
                               for name in ("development", "validation", "test"))
              else "MEASURED PILOT")
    lines = [
        "# Phase 11.3 — Ground-Truth Hand Detection Benchmark",
        "",
        f"**Status: {status}**",
        "",
        "**Baseline revision audited:** `4f7a5b029f4d6c9463d737fd58d22ae20eed3649`.",
        "",
        "Only human-assigned labels are admissible as ground truth. Ambiguous frames are "
        "excluded from binary metrics. Frame-level detection is not gesture-recognition accuracy.",
        "",
        "## Dataset and provenance",
        "",
        f"- Annotation schema: `{_SCHEMA_VERSION}`.",
        f"- Landmark coordinate system: `{_COORDINATE_SYSTEM}`.",
        f"- Dataset split method: {manifest.split_method}",
        f"- Split seed: `{manifest.split_seed}`.",
        f"- Annotation license: `{manifest.annotation_license or 'not assigned; maintainer review required'}`.",
        f"- Selected split: `{result['split']}`; videos: {len(result['video_ids'])}; "
        f"annotations: {result['annotation_count']}; ambiguous: {result['ambiguous_count']}.",
        f"- Total annotation rows: {result['total_dataset_annotations']}.",
        "- Source videos are referenced in place and are not copied into the dataset.",
        "",
        "| Split | Video groups | Labelled frames | Ambiguous frames |",
        "|---|---:|---:|---:|",
    ]
    for split_name, counts in split_counts.items():
        lines.append(
            f"| {split_name} | {counts['videos']} | {counts['frames']} | {counts['ambiguous']} |"
        )
    lines.extend([
        "",
        "| Video ID | Source | License | Attribution requirement | Split | Duration | FPS | Resolution | SHA-256 |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ])
    for video in manifest.videos:
        lines.append(
            f"| `{video.video_id}` | {video.source} | {video.license} | {video.attribution} | {video.split} | "
            f"{video.duration_seconds:.2f}s | {video.fps:.3f} | {video.width}×{video.height} | "
            f"`{video.sha256}` |"
        )
    lines.extend(["", "Excluded local inventory with unknown provenance/license is recorded below. "
                  "It is not a distributable dataset and is never used for benchmark inference.",
                  "", "| File | FPS | Duration | Resolution | SHA-256 | Attribution | Decision |",
                  "|---|---:|---:|---:|---|---|---|"])
    for item in manifest.excluded_inventory:
        lines.append(
            f"| `{item['path']}` | {item['fps']:.3f} | {item['duration_seconds']:.2f}s | "
            f"{item['width']}×{item['height']} | `{item['sha256']}` | "
            f"{item.get('attribution', 'Unknown')} | "
            f"{item.get('decision', 'excluded: unknown provenance/license')} |"
        )
    lines.extend(["", "Local model inventory (not included in this repository):", "",
                  "| Path | Size (bytes) | SHA-256 |",
                  "|---|---:|---|"])
    for model in manifest.model_inventory:
        lines.append(f"| `{model['path']}` | {model['size_bytes']} | `{model['sha256']}` |")
    lines.extend([
        "",
        "Model files were present locally and are ignored by Git. The model README describes "
        "upstream asset repositories/licenses, but the origin/revision of each exact local "
        "artifact was not independently established during this benchmark phase.",
    ])
    lines.extend([
        "",
        "## Annotation protocol and split",
        "",
        "Human annotators use the original decoded frame in the annotation tool. The detector "
        "is never run by that tool and never supplies labels. Presence labels are `present`, "
        "`absent`, or `ambiguous`; ambiguous frames are excluded. Frame identity is "
        "`video_id` + zero-based `frame_index`; timestamps are nominal CFR frame timestamps "
        "rounded to milliseconds. Landmark coordinates are normalized to image width/height.",
        "",
        "No webcam footage has been added; capture it only for this dataset with explicit "
        "participant consent and a documented right to retain and share it.",
        "",
        "Splits are grouped by complete video/recording session; a session cannot occur in more "
        "than one split. The two licensed clips currently occupy development and validation. "
        "There is no held-out test recording, so a held-out test score is unavailable and "
        "threshold tuning must not use validation/test interchangeably.",
        "",
        "## Model and configuration",
        "",
        f"- Python / UVL / OpenCV / MediaPipe / NumPy / Pydantic: "
        f"{result['runtime']['python']} / {result['runtime']['universal_vision_library']} / "
        f"{result['runtime']['opencv']} / {result['runtime']['mediapipe']} / "
        f"{result['runtime']['numpy']} / {result['runtime']['pydantic']}.",
        f"- Model: `{result['model']['path']}` ({result['model']['size_bytes']} bytes), "
        f"SHA-256 `{result['model']['sha256']}`.",
        f"- Existing UVL adapter config: `{json.dumps(result['configuration'], sort_keys=True)}`.",
        "",
        "## Detection metrics",
        "",
        "| TP | FP | FN | TN | Ambiguous excluded | Precision | Recall | F1 | Detection rate | FP/frame |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {m['true_positives']} | {m['false_positives']} | {m['false_negatives']} | "
        f"{m['true_negatives']} | {m['ambiguous_excluded']} | {_fmt(m['precision'])} | "
        f"{_fmt(m['recall'])} | {_fmt(m['f1'])} | {_fmt(m['frame_detection_rate'])} | "
        f"{_fmt(m['false_positives_per_frame'])} |",
        "",
        "Frame detection rate is the fraction of labelled, non-ambiguous frames where at least "
        "one hand was detected. It is not gesture recognition accuracy.",
        "",
        "## Results by condition",
        "",
    ])
    for condition, groups in result["by_condition"].items():
        lines.extend([f"### {condition.replace('_', ' ').title()}", "",
                      "| Category | Frames | TP | FP | FN | TN | Precision | Recall | F1 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label, stats in groups.items():
            lines.append(
                f"| {label} | {stats['frame_count']} | {stats['true_positives']} | "
                f"{stats['false_positives']} | {stats['false_negatives']} | "
                f"{stats['true_negatives']} | {_fmt(stats['precision'])} | "
                f"{_fmt(stats['recall'])} | {_fmt(stats['f1'])} |"
            )
        lines.append("")
    lm = result["landmarks"]
    lines.extend([
        "## Landmark metrics",
        "",
        f"Reference scale: {lm['reference_scale']}. PCK thresholds are 0.05 and 0.10 times "
        "that diagonal. Hand matching minimizes total landmark-centroid distance in "
        "normalized image coordinates.",
        "",
        "| Point group | Count | Mean normalized error | Median normalized error | PCK@0.05 | PCK@0.10 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for group in ("visible", "occluded"):
        stats = lm[group]
        lines.append(
            f"| {group} | {stats['landmark_count']} | {_fmt(stats['mean_normalized_error'])} | "
            f"{_fmt(stats['median_normalized_error'])} | {_fmt(stats['pck_at_0_05'])} | "
            f"{_fmt(stats['pck_at_0_10'])} |"
        )
    lines.extend(["", "## Failure examples", ""])
    if result["failure_examples"]:
        lines.extend(["| Video | Frame | Timestamp (ms) | Failure |", "|---|---:|---:|---|"])
        for failure in result["failure_examples"]:
            lines.append(
                f"| `{failure['video_id']}` | {failure['frame_index']} | "
                f"{failure['timestamp_ms']} | {failure['kind']} |"
            )
    else:
        lines.append("No labelled false positives or false negatives are available.")
    if result["total_dataset_annotations"] == 0:
        limitation = (
            "No human annotations have been completed. Accuracy metrics are unavailable, no "
            "failure examples can be claimed, and UVL hand-detection accuracy has not been "
            "established."
        )
    elif split_counts["test"]["frames"] == 0:
        limitation = (
            "Human-labelled pilot metrics exist only for development/validation data; no "
            "held-out test recording has labels, so these results do not establish held-out "
            "accuracy."
        )
    else:
        limitation = (
            "Metrics are measured on this pilot's held-out test frames only. They are not a "
            "statistical-significance claim or evidence of Production Readiness."
        )
    lines.extend([
        "",
        "## Limitations and reproduction",
        "",
        f"{limitation} The two licensed source videos do not cover the planned range of poses, "
        "lighting, occlusion, distance, "
        "orientation, and blur. No statistical-significance claim is made.",
        "",
        "Annotate frames with `python scripts/annotate_hand_dataset.py --video-id "
        "<video_id> --every-n-frames 25 --max-frames 20`; the tool resumes from "
        "`annotations.local.json` and saves only human-entered labels. Then run "
        "`python scripts/benchmark_hand_detection.py --split development --annotations "
        "data/hand_detection_benchmark/annotations.local.json` and, after freezing "
        "thresholds, run the same command with `--split test`. Model downloads and dependency "
        "installation are not performed.",
        "",
        "The software remains under AGPL-3.0-only. Source-video licenses remain asset-specific; "
        "the annotation dataset license is unassigned pending maintainer review. UVL is not "
        "marked Production Ready.",
        "",
    ])
    return "\n".join(lines)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(path)


def run_benchmark(manifest_path: Path, annotations_path: Path, model_path: Path, split: str,
                  results_path: Path, report_path: Path) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    document = load_annotations(annotations_path)
    result = evaluate(manifest, document, split=split, model_path=model_path)
    _atomic_write(results_path, json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _atomic_write(report_path, render_report(manifest, result))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    parser.add_argument("--annotations", type=Path, default=_DEFAULT_ANNOTATIONS)
    parser.add_argument("--model", type=Path, default=_DEFAULT_MODEL)
    parser.add_argument("--split", choices=("development", "validation", "test", "all"), default="test")
    parser.add_argument("--results", type=Path, default=_DEFAULT_RESULTS)
    parser.add_argument("--report", type=Path, default=_DEFAULT_REPORT)
    args = parser.parse_args()
    try:
        result = run_benchmark(args.manifest, args.annotations, args.model, args.split,
                               args.results, args.report)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"benchmark error: {exc}\n")
    print(json.dumps({
        "status": result["status"],
        "split": result["split"],
        "annotations": result["annotation_count"],
        "metrics": result["metrics"],
        "results_path": str(args.results),
        "report_path": str(args.report),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from pathlib import Path

import pytest
import numpy as np
from pydantic import ValidationError

from scripts.benchmark_hand_detection import (
    AnnotationDocument,
    FrameAnnotation,
    HandLandmarks,
    LandmarkPoint,
    VideoManifest,
    VideoRecord,
    _SelectedVideoSource,
    confusion_metrics,
    landmark_metrics,
    render_report,
    validate_annotation_references,
)
from universal_vision.perception.frames import Frame
from universal_vision.perception.sources import VideoFileSource


def _annotation(index=0, presence="present", **updates):
    values = {
        "video_id": "sample",
        "frame_index": index,
        "timestamp_ms": index * 40,
        "hand_presence": presence,
        "hand_count": 1 if presence == "present" else 0 if presence == "absent" else None,
        "visibility": "clear" if presence == "present" else "not_applicable",
        "lighting": "normal" if presence == "present" else "not_applicable",
        "occlusion": "none" if presence == "present" else "not_applicable",
        "orientation": "palm_to_camera" if presence == "present" else "not_applicable",
        "distance": "medium" if presence == "present" else "not_applicable",
        "blur": "none" if presence == "present" else "not_applicable",
        "hand_poses": ["open_palm"] if presence == "present" else [],
        "hands": [],
    }
    values.update(updates)
    return FrameAnnotation(**values)


def _video(**updates):
    values = {
        "video_id": "sample",
        "path": "data/sample.mp4",
        "sha256": "a" * 64,
        "size_bytes": 100,
        "duration_seconds": 4.0,
        "fps": 25.0,
        "frame_count": 100,
        "width": 640,
        "height": 480,
        "source": "test fixture",
        "license": "test",
        "license_url": "https://example.test/license",
        "attribution": "test attribution",
        "session_id": "sample_session",
        "split": "development",
    }
    values.update(updates)
    return VideoRecord(**values)


def _manifest(videos=None):
    return VideoManifest(
        schema_version="1.0.0",
        split_seed=113,
        split_method="group videos",
        annotation_license=None,
        videos=videos or [_video()],
        excluded_inventory=[],
        model_inventory=[],
    )


def test_annotation_schema_rejects_missing_presence_label_and_count():
    values = _annotation().model_dump()
    values.pop("hand_presence")
    with pytest.raises(ValidationError):
        FrameAnnotation(**values)

    values = _annotation().model_dump()
    values["hand_count"] = None
    with pytest.raises(ValidationError, match="Present frames require hand_count"):
        FrameAnnotation(**values)

    with pytest.raises(ValidationError, match="coordinate_system"):
        AnnotationDocument(schema_version="1.0.0", annotations=[])


def test_annotation_rejects_duplicate_frame_references():
    with pytest.raises(ValidationError, match="Duplicate video_id/frame_index"):
        AnnotationDocument(
            schema_version="1.0.0",
            coordinate_system="normalized_image_xy_0_to_1",
            annotations=[_annotation(index=3), _annotation(index=3, presence="ambiguous")],
        )


@pytest.mark.parametrize(
    "point",
    [
        {"index": 0, "x": 1.1, "y": 0.5, "visible": True, "coordinate_valid": True},
        {"index": 0, "x": None, "y": None, "visible": True, "coordinate_valid": True},
        {"index": 0, "x": 0.5, "y": 0.5, "visible": False, "coordinate_valid": False},
    ],
)
def test_landmark_schema_rejects_invalid_coordinates(point):
    with pytest.raises(ValidationError):
        LandmarkPoint(**point)


def test_landmark_schema_requires_exact_ordered_21_point_topology():
    points = [
        LandmarkPoint(index=index, x=None, y=None, visible=False, coordinate_valid=False)
        for index in range(21)
    ]
    with pytest.raises(ValidationError, match="ordered 21-point"):
        HandLandmarks(hand_index=0, points=[points[1], points[0], *points[2:]])


def test_confusion_metrics_exclude_ambiguous_frames_and_cover_empty_predictions():
    examples = [
        _annotation(0, "present"),
        _annotation(1, "absent"),
        _annotation(2, "ambiguous"),
    ]
    result = confusion_metrics(examples, {("sample", 0): 1, ("sample", 1): 0, ("sample", 2): 5})
    assert (result["true_positives"], result["false_positives"],
            result["false_negatives"], result["true_negatives"]) == (1, 0, 0, 1)
    assert result["ambiguous_excluded"] == 1
    assert result["evaluable_frames"] == 2

    empty = confusion_metrics([_annotation(0), _annotation(1)], {})
    assert empty["false_negatives"] == 2
    assert empty["precision"] is None
    assert empty["recall"] == 0.0
    assert empty["f1"] == 0.0


def test_confusion_metrics_all_positive_and_all_negative_edges():
    positives = [_annotation(0), _annotation(1)]
    positive_result = confusion_metrics(positives, {("sample", 0): 1, ("sample", 1): 2})
    assert positive_result["true_positives"] == 2
    assert positive_result["precision"] == positive_result["recall"] == positive_result["f1"] == 1.0
    assert positive_result["true_negatives"] == 0

    negatives = [_annotation(0, "absent"), _annotation(1, "absent")]
    negative_result = confusion_metrics(negatives, {})
    assert negative_result["true_negatives"] == 2
    assert negative_result["precision"] is None
    assert negative_result["recall"] is None
    assert negative_result["f1"] is None


def test_precision_recall_and_f1_for_mixed_predictions():
    examples = [
        _annotation(0, "present"),
        _annotation(1, "present"),
        _annotation(2, "absent"),
        _annotation(3, "absent"),
    ]
    result = confusion_metrics(
        examples,
        {("sample", 0): 1, ("sample", 1): 0, ("sample", 2): 1, ("sample", 3): 0},
    )
    assert (result["true_positives"], result["false_positives"],
            result["false_negatives"], result["true_negatives"]) == (1, 1, 1, 1)
    assert result["precision"] == result["recall"] == result["f1"] == 0.5


def test_manifest_rejects_recording_session_split_leakage():
    with pytest.raises(ValidationError, match="Recording sessions appear in multiple splits"):
        _manifest([
            _video(video_id="dev", split="development"),
            _video(video_id="test", sha256="b" * 64, split="test"),
        ])


def test_manifest_rejects_identical_assets_in_separate_video_records():
    with pytest.raises(ValidationError, match="Identical video content"):
        _manifest([
            _video(video_id="first"),
            _video(video_id="duplicate", split="validation"),
        ])


def test_annotation_references_must_match_known_video_frame_and_nominal_timestamp():
    manifest = _manifest()
    validate_annotation_references(manifest, AnnotationDocument(
        schema_version="1.0.0", coordinate_system="normalized_image_xy_0_to_1",
        annotations=[_annotation(index=1)]
    ))
    with pytest.raises(ValueError, match="timestamp"):
        validate_annotation_references(manifest, AnnotationDocument(
            schema_version="1.0.0",
            coordinate_system="normalized_image_xy_0_to_1",
            annotations=[_annotation(index=1, timestamp_ms=50)],
        ))
    with pytest.raises(ValueError, match="outside video"):
        validate_annotation_references(manifest, AnnotationDocument(
            schema_version="1.0.0",
            coordinate_system="normalized_image_xy_0_to_1",
            annotations=[_annotation(index=100, timestamp_ms=4000)],
        ))


def test_selected_frame_source_is_uvl_video_source_and_preserves_requested_indices(monkeypatch):
    source = _SelectedVideoSource(Path("sample.mp4"), _video(), [1, 3])
    assert isinstance(source, VideoFileSource)
    source._capture = object()
    source._fake_cursor = 0

    def fake_read(self):
        index = self._fake_cursor
        self._fake_cursor += 1
        if index >= 4:
            return None
        return Frame(np.zeros((2, 2, 3), dtype=np.uint8), f"frame-{index:08d}",
                     index / 25, color_space="BGR")

    monkeypatch.setattr(VideoFileSource, "read", fake_read)
    first = source.read()
    second = source.read()

    assert first.frame_id == "frame-00000001"
    assert second.frame_id == "frame-00000003"
    assert first.timestamp == pytest.approx(1 / 25)
    assert second.timestamp == pytest.approx(3 / 25)
    assert source.read() is None


def test_landmark_metrics_report_visible_and_occluded_points_separately():
    points = [
        LandmarkPoint(
            index=index,
            x=(index % 5) / 10,
            y=(index // 5) / 10,
            visible=index != 0,
            coordinate_valid=True,
        )
        for index in range(21)
    ]
    annotation = _annotation(
        hands=[HandLandmarks(hand_index=0, points=points)],
    )
    predicted = [(point.x, point.y) for point in points]
    metrics = landmark_metrics(
        [annotation], {("sample", 0): [predicted]}
    )
    assert metrics["matched_hand_pairs"] == 1
    assert metrics["visible"]["landmark_count"] == 20
    assert metrics["occluded"]["landmark_count"] == 1
    assert metrics["visible"]["mean_normalized_error"] == 0.0
    assert metrics["visible"]["pck_at_0_05"] == 1.0


def test_report_generation_is_deterministic():
    manifest = _manifest()
    result = {
        "status": "PARTIAL",
        "coordinate_system": "normalized_image_xy_0_to_1",
        "annotation_count": 0,
        "total_dataset_annotations": 0,
        "ambiguous_count": 0,
        "video_ids": [],
        "split": "test",
        "dataset_annotation_counts": {
            "development": {"videos": 0, "frames": 0, "ambiguous": 0},
            "validation": {"videos": 0, "frames": 0, "ambiguous": 0},
            "test": {"videos": 0, "frames": 0, "ambiguous": 0},
        },
        "runtime": {"python": "3.11", "universal_vision_library": "0.1",
                    "opencv": "5", "mediapipe": "1", "numpy": "2", "pydantic": "2"},
        "model": {"path": "models/hand_landmarker.task", "size_bytes": 1, "sha256": "a" * 64},
        "configuration": {"running_mode": "VIDEO"},
        "metrics": confusion_metrics([], {}),
        "by_condition": {},
        "landmarks": {
            "reference_scale": "test hand diagonal",
            "visible": {"landmark_count": 0, "mean_normalized_error": None,
                        "median_normalized_error": None, "pck_at_0_05": None, "pck_at_0_10": None},
            "occluded": {"landmark_count": 0, "mean_normalized_error": None,
                         "median_normalized_error": None, "pck_at_0_05": None, "pck_at_0_10": None},
        },
        "failure_examples": [],
    }
    assert render_report(manifest, result) == render_report(manifest, result)

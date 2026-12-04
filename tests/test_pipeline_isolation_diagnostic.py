import numpy as np

from scripts.isolate_mediapipe_pipeline import (
    _direct_rgb,
    _fourcc_text,
    _image_summary,
    _media_pipe_timestamp_records,
    _property_status,
    _rgb_comparison,
)
from universal_vision.perception.frames import Frame
from universal_vision.perception.preprocessing import FramePreprocessor


def test_direct_rgb_matches_uvl_frame_preprocessor_pixel_for_pixel() -> None:
    image = np.array([[[1, 23, 245], [18, 90, 201]]], dtype=np.uint8)
    frame = Frame(image, "frame-1", 1.0, color_space="BGR")

    direct_rgb = _direct_rgb(frame)
    adapter_rgb = FramePreprocessor(output_color_space="RGB").process(frame).image

    assert direct_rgb.tolist() == [[[245, 23, 1], [201, 90, 18]]]
    assert _rgb_comparison(direct_rgb, adapter_rgb)["exact_equal"] is True


def test_rgb_comparison_reports_channel_order_mismatch() -> None:
    direct_rgb = np.array([[[10, 20, 30]]], dtype=np.uint8)
    wrong_rgb = direct_rgb[..., ::-1].copy()

    result = _rgb_comparison(direct_rgb, wrong_rgb)

    assert result["exact_equal"] is False
    assert result["different_channel_values"] == 2
    assert result["max_absolute_difference"] == 20


def test_capture_property_status_does_not_call_zero_unsupported() -> None:
    assert _property_status(None) == "unavailable"
    assert _property_status(-1.0) == "negative_backend_value_support_unknown"
    assert _property_status(0.0) == "zero_reported_support_ambiguous"
    assert _property_status(30.0) == "reported"


def test_fourcc_decodes_reported_little_endian_code() -> None:
    value = ord("M") | ord("J") << 8 | ord("P") << 16 | ord("G") << 24

    assert _fourcc_text(float(value)) == "MJPG"
    assert _fourcc_text(0.0) is None
    assert _fourcc_text(22.0) is None


def test_media_pipe_timestamp_records_report_millisecond_collisions() -> None:
    image = np.zeros((1, 1, 3), dtype=np.uint8)
    frames = [
        Frame(image, "frame-1", 1.0001, color_space="BGR"),
        Frame(image, "frame-2", 1.0002, color_space="BGR"),
        Frame(image, "frame-3", 1.0341, color_space="BGR"),
    ]

    records, summary = _media_pipe_timestamp_records(frames)

    assert [record["mediapipe_timestamp_ms"] for record in records] == [1000, 1001, 1034]
    assert [record["timestamp_adjustment_ms"] for record in records] == [0, 1, 0]
    assert [frame.timestamp for frame in frames] == [1.0001, 1.0002, 1.0341]
    assert summary["frames_with_collision_adjustment"] == 1


def test_image_summary_aggregates_quality_and_duplicate_frame_metrics() -> None:
    image = {
        "width": 640,
        "height": 480,
        "channels": 3,
        "dtype": "uint8",
        "frame_color_space": "BGR",
        "mean_brightness": 100.0,
        "contrast_stddev": 20.0,
        "blur_focus_indicator": {"score": 40.0},
        "raw_sha256": "same",
    }

    summary = _image_summary([{"image": image}, {"image": dict(image, mean_brightness=120.0)}])

    assert summary["dimensions"] == [(640, 480)]
    assert summary["mean_frame_brightness"] == 110.0
    assert summary["mean_frame_contrast_stddev"] == 20.0
    assert summary["mean_blur_focus_indicator"] == 40.0
    assert summary["identical_full_resolution_adjacent_frame_pairs"] == 1

"""Interactively label sampled original video frames without running a detector."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.benchmark_hand_detection import (
    AnnotationDocument,
    FrameAnnotation,
    HandLandmarks,
    LandmarkPoint,
    load_annotations,
    load_manifest,
    validate_annotation_references,
)


_DEFAULT_MANIFEST = _ROOT / "data" / "hand_detection_benchmark" / "manifest.json"
_DEFAULT_ANNOTATIONS = _ROOT / "data" / "hand_detection_benchmark" / "annotations.local.json"
_TOPOLOGY = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)


def _choose(prompt: str, values: tuple[str, ...], default: str) -> str:
    while True:
        answer = input(f"{prompt} [{'/'.join(values)}] (default {default}): ").strip().lower()
        if not answer:
            return default
        if answer in values:
            return answer
        print("Choose one of the listed values.")


def _present_metadata() -> dict[str, Any]:
    return {
        "visibility": _choose("Hand visibility", ("clear", "partial", "barely_visible", "unknown"), "unknown"),
        "lighting": _choose("Lighting", ("normal", "dim", "backlit", "uneven", "unknown"), "unknown"),
        "occlusion": _choose("Occlusion", ("none", "partial", "heavy", "unknown"), "unknown"),
        "orientation": _choose(
            "Orientation", ("palm_to_camera", "back_to_camera", "side", "rotated", "unknown"), "unknown"
        ),
        "distance": _choose("Distance", ("close", "medium", "far", "unknown"), "unknown"),
        "blur": _choose("Blur", ("none", "motion", "defocus", "unknown"), "unknown"),
    }


def _empty_metadata() -> dict[str, Any]:
    return {
        "visibility": "not_applicable",
        "lighting": "not_applicable",
        "occlusion": "not_applicable",
        "orientation": "not_applicable",
        "distance": "not_applicable",
        "blur": "not_applicable",
    }


def _fit_for_display(image, cv2, max_width: int, max_height: int):
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return image.copy(), scale
    displayed = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
    return displayed, scale


def _collect_landmarks(frame, hand_index: int, cv2, window: str,
                       max_width: int, max_height: int) -> HandLandmarks | None:
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    clicks: list[tuple[int, int]] = []
    cv2.setMouseCallback(window, lambda event, x, y, _flags, _param:
                         clicks.append((round(x / scale), round(y / scale)))
                         if event == cv2.EVENT_LBUTTONDOWN else None)
    points: list[LandmarkPoint] = []
    while len(points) < 21:
        point_index = len(points)
        canvas, display_scale = _fit_for_display(frame, cv2, max_width, max_height)
        for point in points:
            if point.coordinate_valid and point.x is not None and point.y is not None:
                marker = (round(point.x * (width - 1) * display_scale),
                          round(point.y * (height - 1) * display_scale))
                cv2.circle(canvas, marker, 4, (0, 255, 0), -1)
        cv2.putText(canvas, f"Hand {hand_index + 1}: click {point_index + 1}/21 "
                    f"{_TOPOLOGY[point_index]} | n=not visible, u=undo, q=cancel",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF
        if clicks:
            x, y = clicks.pop(0)
            x = max(0, min(width - 1, x))
            y = max(0, min(height - 1, y))
            points.append(LandmarkPoint(
                index=point_index,
                x=x / max(width - 1, 1),
                y=y / max(height - 1, 1),
                visible=True,
                coordinate_valid=True,
            ))
        elif key == ord("n"):
            points.append(LandmarkPoint(
                index=point_index, x=None, y=None, visible=False, coordinate_valid=False
            ))
        elif key == ord("u") and points:
            points.pop()
        elif key == ord("q"):
            return None
    return HandLandmarks(hand_index=hand_index, points=points)


def _annotate_one(frame, video_id: str, frame_index: int, fps: float, cv2,
                  window: str, max_width: int, max_height: int) -> FrameAnnotation | None | str:
    original, _ = _fit_for_display(frame, cv2, max_width, max_height)
    cv2.putText(original, "p=present  a=absent  u=ambiguous  s=skip  q=save and quit",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow(window, original)
    key = cv2.waitKey(0) & 0xFF
    if key == ord("s"):
        return None
    if key == ord("q"):
        return "quit"
    if key not in (ord("p"), ord("a"), ord("u")):
        print("Unrecognized key; frame left unlabelled.")
        return None

    label = {ord("p"): "present", ord("a"): "absent", ord("u"): "ambiguous"}[key]
    timestamp_ms = round(frame_index * 1000 / fps)
    if label == "present":
        while True:
            raw_count = input("Visible hand count (positive integer): ").strip()
            try:
                hand_count = int(raw_count)
                if hand_count > 0:
                    break
            except ValueError:
                pass
            print("Enter an integer greater than zero.")
        metadata = _present_metadata()
        raw_poses = input(
            "Pose labels, comma-separated (open_palm/fist/peace/pointing/other/unknown): "
        ).strip().lower()
        poses = [pose.strip() for pose in raw_poses.split(",") if pose.strip()]
        if not poses or any(pose not in {"open_palm", "fist", "peace", "pointing", "other", "unknown"}
                            for pose in poses):
            raise ValueError("Provide one or more valid hand-pose labels")
        hands = []
        if input("Annotate 21 landmarks for each hand? [y/N]: ").strip().lower() == "y":
            for hand_index in range(hand_count):
                annotated = _collect_landmarks(frame, hand_index, cv2, window, max_width, max_height)
                if annotated is None:
                    return "quit"
                hands.append(annotated)
        return FrameAnnotation(
            video_id=video_id, frame_index=frame_index, timestamp_ms=timestamp_ms,
            hand_presence="present", hand_count=hand_count, **metadata,
            hand_poses=poses, hands=hands,
        )
    if label == "absent":
        return FrameAnnotation(
            video_id=video_id, frame_index=frame_index, timestamp_ms=timestamp_ms,
            hand_presence="absent", hand_count=0, **_empty_metadata(), hand_poses=[], hands=[],
        )
    return FrameAnnotation(
        video_id=video_id, frame_index=frame_index, timestamp_ms=timestamp_ms,
        hand_presence="ambiguous", hand_count=None, **_empty_metadata(), hand_poses=[], hands=[],
    )


def _write_document(path: Path, document: AnnotationDocument) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(document.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def annotate(manifest_path: Path, annotations_path: Path, video_id: str, every_n_frames: int,
             max_frames: int | None, start_frame: int, end_frame: int | None,
             max_width: int, max_height: int) -> int:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("The annotation UI requires the existing optional OpenCV dependency") from exc

    manifest = load_manifest(manifest_path)
    document = (load_annotations(annotations_path) if annotations_path.is_file()
                else AnnotationDocument(
                    schema_version="1.0.0",
                    coordinate_system="normalized_image_xy_0_to_1",
                    annotations=[],
                ))
    validate_annotation_references(manifest, document)
    video = next((record for record in manifest.videos if record.video_id == video_id), None)
    if video is None:
        raise ValueError(f"Unknown video_id {video_id!r}")
    source_path = manifest_path.resolve().parents[2] / video.path
    if not source_path.is_file():
        raise FileNotFoundError(f"Source video is unavailable: {source_path}")
    if _sha256_file(source_path) != video.sha256:
        raise ValueError(f"Source video hash differs from manifest: {source_path}")
    annotated = {(item.video_id, item.frame_index) for item in document.annotations}
    selected = [
        index for index in range(start_frame, min(end_frame or video.frame_count, video.frame_count),
                                 every_n_frames)
        if (video_id, index) not in annotated
    ]
    if max_frames is not None:
        selected = selected[:max_frames]
    if not selected:
        print("No unlabelled selected frames remain.")
        return 0

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open source video: {source_path}")
    window = f"UVL Human Annotation — {video_id}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, max_width, max_height)
    iterator = iter(selected)
    target = next(iterator, None)
    cursor = 0
    completed = 0
    try:
        while target is not None:
            okay, frame = capture.read()
            if not okay or frame is None:
                raise RuntimeError(f"Failed to decode selected frame {target} from {source_path}")
            index = cursor
            cursor += 1
            if index != target:
                continue
            annotation = _annotate_one(frame, video_id, index, video.fps, cv2,
                                       window, max_width, max_height)
            if annotation == "quit":
                break
            if annotation is not None:
                document = AnnotationDocument(
                    schema_version="1.0.0",
                    coordinate_system="normalized_image_xy_0_to_1",
                    annotations=[*document.annotations, annotation],
                )
                validate_annotation_references(manifest, document)
                _write_document(annotations_path, document)
                completed += 1
                print(f"Saved {video_id} frame {index} ({annotation.hand_presence}).")
            target = next(iterator, None)
    finally:
        capture.release()
        cv2.destroyWindow(window)
    print(f"Completed {completed} new annotations; {len(document.annotations)} total in {annotations_path}.")
    return completed


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    parser.add_argument("--annotations", type=Path, default=_DEFAULT_ANNOTATIONS)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--every-n-frames", type=int, default=25)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--max-width", type=int, default=1280)
    parser.add_argument("--max-height", type=int, default=720)
    args = parser.parse_args()
    if args.every_n_frames < 1 or args.start_frame < 0:
        parser.error("--every-n-frames must be positive and --start-frame non-negative")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.end_frame is not None and args.end_frame <= args.start_frame:
        parser.error("--end-frame must be greater than --start-frame")
    try:
        annotate(args.manifest, args.annotations, args.video_id, args.every_n_frames,
                 args.max_frames, args.start_frame, args.end_frame, args.max_width, args.max_height)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"annotation error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unique per-frame entity IDs and deterministic IoU-based track association."""

from dataclasses import dataclass

from universal_vision.perception.models import Detection
from universal_vision.scene.entities import EntityType
from universal_vision.scene.observations import BoundingBox


class EntityIdManager:
    def __init__(self) -> None:
        self._counter = 0

    def create(self, source: str, frame_id: str) -> str:
        self._counter += 1
        return f"{source}:{frame_id}:{self._counter}"


@dataclass(frozen=True)
class _Track:
    track_id: str
    entity_type: EntityType
    label: str | None
    source: str
    box: BoundingBox | None


class TrackingIdentityAssociator:
    """Associates detections only by same-class bounding-box IoU per consecutive frame."""

    def __init__(self, minimum_iou: float = 0.25) -> None:
        if not 0 < minimum_iou <= 1:
            raise ValueError("minimum_iou must be within (0, 1]")
        self.minimum_iou = minimum_iou
        self._tracks: tuple[_Track, ...] = ()
        self._counter = 0

    def assign(self, detections: tuple[Detection, ...]) -> tuple[str, ...]:
        candidates: list[tuple[float, int, int]] = []
        for detection_index, detection in enumerate(detections):
            if detection.bounding_box is None:
                continue
            for track_index, track in enumerate(self._tracks):
                if (track.entity_type == detection.entity_type and track.label == detection.label
                        and track.source == detection.source and track.box is not None):
                    score = _iou(detection.bounding_box, track.box)
                    if score >= self.minimum_iou:
                        candidates.append((score, detection_index, track_index))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        assigned: dict[int, str] = {}
        used_tracks: set[int] = set()
        for _, detection_index, track_index in candidates:
            if detection_index not in assigned and track_index not in used_tracks:
                assigned[detection_index] = self._tracks[track_index].track_id
                used_tracks.add(track_index)

        current_tracks: list[_Track] = []
        track_ids = []
        for index, detection in enumerate(detections):
            track_id = assigned.get(index)
            if track_id is None:
                self._counter += 1
                track_id = f"track-{self._counter:08d}"
            track_ids.append(track_id)
            current_tracks.append(_Track(track_id, detection.entity_type, detection.label,
                                         detection.source, detection.bounding_box))
        self._tracks = tuple(current_tracks)
        return tuple(track_ids)

    def reset(self) -> None:
        self._tracks = ()


def _iou(first: BoundingBox, second: BoundingBox) -> float:
    x1, y1 = max(first.x_min, second.x_min), max(first.y_min, second.y_min)
    x2, y2 = min(first.x_max, second.x_max), min(first.y_max, second.y_max)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (first.x_max - first.x_min) * (first.y_max - first.y_min)
    area_b = (second.x_max - second.x_min) * (second.y_max - second.y_min)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0

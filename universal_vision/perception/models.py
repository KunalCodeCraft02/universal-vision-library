"""Backend capability metadata and raw normalized detection records."""

from dataclasses import dataclass, field
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from universal_vision.scene.entities import EntityType
from universal_vision.scene.observations import BoundingBox, Landmark


class DetectorCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_types: frozenset[EntityType]
    landmarks: bool = False
    bounding_boxes: bool = False
    classifications: bool = False
    max_entities: int | None = Field(default=None, ge=1)
    cpu_supported: bool = True
    features: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Detection:
    entity_type: EntityType
    label: str | None
    confidence: float | None
    bounding_box: BoundingBox | None = None
    landmarks: tuple[Landmark, ...] = ()
    attributes: dict[str, Any] = field(default_factory=dict)
    source: str = "unknown"
    landmark_topology: str | None = None
    tracking_id: str | None = None
    tracking_policy: Literal["associate", "native", "none"] = "associate"

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("Detection source must not be empty")
        if self.confidence is not None and (not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0):
            raise ValueError("Detection confidence must be finite and within [0, 1]")
        if self.tracking_policy not in {"associate", "native", "none"}:
            raise ValueError("tracking_policy must be associate, native, or none")
        if self.tracking_id is not None and (not isinstance(self.tracking_id, str) or not self.tracking_id):
            raise ValueError("tracking_id must be a non-empty string when supplied")


@dataclass(frozen=True)
class DetectionBatch:
    detections: tuple[Detection, ...] = ()

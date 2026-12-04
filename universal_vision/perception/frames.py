"""Backend-neutral image frame records and source protocol."""

from dataclasses import dataclass
import math
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Frame:
    image: object
    frame_id: str
    timestamp: float
    color_space: str = "BGR"
    source: str = "unknown"
    stream_id: str | None = None

    def __post_init__(self) -> None:
        if not self.frame_id:
            raise ValueError("frame_id must not be empty")
        if not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("Frame timestamp must be finite and non-negative")
        if self.color_space not in {"BGR", "RGB", "GRAY"}:
            raise ValueError("color_space must be BGR, RGB, or GRAY")
        if self.stream_id is not None and (not isinstance(self.stream_id, str) or not self.stream_id.strip()):
            raise ValueError("stream_id must be a non-empty string when supplied")
        shape = getattr(self.image, "shape", None)
        if shape is None or len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError("Frame image must have non-empty height and width dimensions")

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@runtime_checkable
class FrameSource(Protocol):
    def initialize(self) -> None: ...
    def read(self) -> Frame | None: ...
    def close(self) -> None: ...

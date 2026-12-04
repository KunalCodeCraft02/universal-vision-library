"""Typed interface for perception backends; no backend is bundled here."""

from typing import Protocol, runtime_checkable

from universal_vision.perception.frames import Frame
from universal_vision.perception.models import DetectionBatch, DetectorCapabilities


@runtime_checkable
class PerceptionBackend(Protocol):
    @property
    def name(self) -> str: ...

    def initialize(self) -> None: ...

    def detect(self, frame: Frame) -> object: ...

    def process_frame(self, frame: Frame) -> DetectionBatch: ...

    def get_capabilities(self) -> DetectorCapabilities: ...

    def close(self) -> None:
        """Release backend resources; implementations should be idempotent."""
        ...

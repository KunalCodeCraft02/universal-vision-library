"""Perception adapter interfaces and backend management."""

from universal_vision.perception.frames import Frame
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.models import Detection, DetectionBatch, DetectorCapabilities

__all__ = ["Detection", "DetectionBatch", "DetectorCapabilities", "Frame", "PerceptionManager"]

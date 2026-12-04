"""Foundational contracts for Universal Vision Library."""

from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import BoundingBox, Landmark, Observation
from universal_vision.scene.relationships import Relationship, RelationshipType
from universal_vision.scene.scene_state import SceneState
from universal_vision.core.engine import VisionEngine, camera_engine
from universal_vision.api import Camera, Image, Video, Vision, create
from universal_vision.config import VisionConfig
from universal_vision.recognition.temporal_hand_motion import TemporalHandMotionConfig, TemporalHandMotionRecognizer
from universal_vision.errors import (
    CameraUnavailableError, ClarificationRequiredError, InvalidCallbackError, InvalidConfigurationError, InvalidInstructionError,
    LocalLLMUnavailableError, MissingDetectorError, ModelUnavailableError, PreviewUnavailableError,
    UnsupportedDetectionError, VisionError,
)

__all__ = [
    "BoundingBox",
    "Entity",
    "EntityType",
    "Landmark",
    "Observation",
    "Relationship",
    "RelationshipType",
    "SceneState",
    "VisionEngine",
    "camera_engine",
    "Camera",
    "Image",
    "Video",
    "Vision",
    "VisionConfig",
    "TemporalHandMotionConfig",
    "TemporalHandMotionRecognizer",
    "create",
    "VisionError",
    "ModelUnavailableError",
    "LocalLLMUnavailableError",
    "InvalidInstructionError",
    "ClarificationRequiredError",
    "UnsupportedDetectionError",
    "CameraUnavailableError",
    "MissingDetectorError",
    "InvalidCallbackError",
    "InvalidConfigurationError",
    "PreviewUnavailableError",
]

__version__ = "0.1.0"

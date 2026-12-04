"""Public, JSON-serializable session configuration."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from universal_vision.rules.schema import RuleDefinition
from universal_vision.recognition.hand_features import HandFeatureRecognizerConfig
from universal_vision.recognition.raised_hands import RaisedHandRecognizerConfig
from universal_vision.recognition.temporal_hand_gestures import TemporalHandGestureConfig
from universal_vision.recognition.temporal_pose_actions import TemporalPoseActionConfig
from universal_vision.recognition.temporal_hand_motion import TemporalHandMotionConfig


class InputKind(StrEnum):
    CAMERA = "camera"
    VIDEO = "video"
    IMAGE = "image"


class MediaPipeBackendConfig(BaseModel):
    """Closed configuration for one MediaPipe Tasks backend."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["mediapipe"] = "mediapipe"
    backend: Literal["hands", "face", "body", "objects", "holistic"]
    model_path: Path
    confidence_threshold: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    max_entities: int = Field(default=4, ge=1)
    delegate: Literal["CPU", "GPU"] = "CPU"
    output_face_blendshapes: bool = False


class UltralyticsBackendConfig(BaseModel):
    """Closed configuration for the optional Ultralytics object detector."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["ultralytics"]
    backend: Literal["objects"] = "objects"
    model_path: Path
    device: str = Field(default="cpu", pattern=r"^(cpu|cuda(?::[0-9]+)?)$")
    confidence_threshold: float = Field(default=0.25, ge=0, le=1, allow_inf_nan=False)
    iou_threshold: float = Field(default=0.7, ge=0, le=1, allow_inf_nan=False)
    image_size: int = Field(default=640, ge=32, le=4096)
    tracking_enabled: bool = False
    tracker_configuration: Literal["botsort.yaml", "bytetrack.yaml", "ocsort.yaml"] = "botsort.yaml"
    class_filter: tuple[int, ...] | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")

    @model_validator(mode="after")
    def validate_class_filter(self) -> "UltralyticsBackendConfig":
        if self.class_filter is not None:
            if not self.class_filter:
                raise ValueError("class_filter must contain at least one class ID; use None for all classes")
            if any(not isinstance(class_id, int) or class_id < 0 for class_id in self.class_filter):
                raise ValueError("class_filter must contain non-negative class IDs")
            if len(self.class_filter) != len(set(self.class_filter)):
                raise ValueError("class_filter must not contain duplicate class IDs")
        return self


ProviderBackendConfig = Annotated[
    MediaPipeBackendConfig | UltralyticsBackendConfig,
    Field(discriminator="provider"),
]


class VisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    instruction: str | None = None
    rule: RuleDefinition | None = None
    input_kind: InputKind = InputKind.CAMERA
    input_path: Path | None = None
    camera_index: int = Field(default=0, ge=0)
    camera_width: int | None = Field(default=None, ge=1)
    camera_height: int | None = Field(default=None, ge=1)
    processing_hz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    debug: bool = False
    modules: tuple[Literal["hands", "face", "body", "objects", "holistic"], ...] = (
        "hands", "face", "body", "objects"
    )
    delegate: Literal["CPU", "GPU"] = "CPU"
    confidence_threshold: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    max_entities: int = Field(default=4, ge=1)
    llm_model_path: Path = Path("models/SmolLM2-135M-Instruct-Q3_K_M.gguf")
    llm_endpoint: str = "http://127.0.0.1:8080/v1"
    hand_model_path: Path = Path("models-local/hand/hand_landmarker.task")
    face_model_path: Path = Path("models-local/face/face_landmarker.task")
    pose_model_path: Path = Path("models-local/pose/pose_landmarker_lite.task")
    object_model_path: Path = Path("models-local/object/efficientdet_lite0_int8.tflite")
    holistic_model_path: Path = Path("models-local/holistic/holistic_landmarker.task")
    provider_backends: tuple[ProviderBackendConfig, ...] | None = None
    hand_feature_recognition: bool = False
    hand_feature_diagnostics: bool = False
    hand_feature_config: HandFeatureRecognizerConfig = Field(default_factory=HandFeatureRecognizerConfig)
    hand_static_gestures: bool = False
    hand_temporal_gestures: bool = False
    temporal_hand_gesture_config: TemporalHandGestureConfig = Field(default_factory=TemporalHandGestureConfig)
    hand_temporal_motion: bool = False
    temporal_hand_motion_config: TemporalHandMotionConfig = Field(default_factory=TemporalHandMotionConfig)
    raised_hand_recognition: bool = False
    raised_hand_config: RaisedHandRecognizerConfig = Field(default_factory=RaisedHandRecognizerConfig)
    temporal_pose_actions: bool = False
    temporal_pose_action_config: TemporalPoseActionConfig = Field(default_factory=TemporalPoseActionConfig)

    @model_validator(mode="after")
    def validate_source_and_request(self) -> "VisionConfig":
        if (self.instruction is None) == (self.rule is None):
            raise ValueError("Provide exactly one of instruction or rule")
        if self.instruction is not None and not self.instruction.strip():
            raise ValueError("instruction must not be empty")
        if self.input_kind in {InputKind.VIDEO, InputKind.IMAGE} and self.input_path is None:
            raise ValueError(f"input_path is required for {self.input_kind.value} input")
        if self.input_kind == InputKind.CAMERA and self.input_path is not None:
            raise ValueError("input_path is only valid for video or image input")
        if len(self.modules) != len(set(self.modules)):
            raise ValueError("modules must not contain duplicates")
        if self.provider_backends is not None:
            names = [item.backend for item in self.provider_backends]
            if len(names) != len(set(names)):
                raise ValueError("provider_backends must not contain duplicate backend names")
        if "holistic" in self.modules and not any(
            item.backend == "holistic" for item in self.provider_backends or ()
        ):
            raise ValueError("Holistic requires an explicit provider_backends model_path")
        return self

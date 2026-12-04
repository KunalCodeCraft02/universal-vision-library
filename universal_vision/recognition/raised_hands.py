"""Deterministic raised-hand recognition over standardized ``pose_33`` data."""

from enum import StrEnum
import json
import math
from typing import TextIO

from pydantic import BaseModel, ConfigDict, Field

from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Landmark, Observation
from universal_vision.scene.scene_state import SceneState


POSE_33_ORDER = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky",
    "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)


class RaisedHandStatus(StrEnum):
    MATCH = "MATCH"          # This side is confidently raised.
    NO_MATCH = "NO_MATCH"    # This side is reliably not raised.
    UNKNOWN = "UNKNOWN"


class RaisedHandClassification(StrEnum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    BOTH = "BOTH"
    NONE = "NONE"
    UNKNOWN = "UNKNOWN"


class RaisedHandUnknownReason(StrEnum):
    MISSING_LANDMARK = "MISSING_LANDMARK"
    LOW_VISIBILITY = "LOW_VISIBILITY"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    MISSING_QUALITY = "MISSING_QUALITY"
    INVALID_COORDINATE = "INVALID_COORDINATE"
    INVALID_QUALITY = "INVALID_QUALITY"
    UNSUPPORTED_TOPOLOGY = "UNSUPPORTED_TOPOLOGY"
    UNSUPPORTED_COORDINATE_SPACE = "UNSUPPORTED_COORDINATE_SPACE"
    AMBIGUOUS_GEOMETRY = "AMBIGUOUS_GEOMETRY"


class RaisedHandRecognizerConfig(BaseModel):
    """Image-normalized quality and vertical separation required per side."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    minimum_landmark_confidence: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    minimum_landmark_visibility: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    minimum_vertical_margin: float = Field(default=0.05, gt=0.0, le=1.0, allow_inf_nan=False)


class EvaluatedLandmark(BaseModel):
    """Supplied normalized landmark values; absent measurements remain absent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    topology_index: int
    x: float | None = None
    y: float | None = None
    z: float | None = None
    confidence: float | None = None
    visibility: float | None = None
    presence: float | None = None
    valid: bool


class RaisedHandSideResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: RaisedHandStatus
    wrist: EvaluatedLandmark | None = None
    shoulder: EvaluatedLandmark | None = None
    vertical_difference: float | None = None
    minimum_vertical_margin: float
    reason_codes: tuple[RaisedHandUnknownReason, ...] = ()


class RaisedHandConditionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: RaisedHandClassification
    status: RaisedHandStatus


class RaisedHandRecognitionResult(BaseModel):
    """Immutable per-person current-pose result and candidate rule outcomes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str
    tracking_id: str | None = None
    stream_id: str | None = None
    left_hand: RaisedHandSideResult
    right_hand: RaisedHandSideResult
    classification: RaisedHandClassification
    # MATCH/NO_MATCH here describes whether at least one hand is raised.
    # Per-label candidate statuses are in condition_results (including NONE).
    status: RaisedHandStatus
    condition_results: tuple[RaisedHandConditionResult, ...]
    source: str
    topology_id: str | None
    coordinate_space: str | None
    minimum_landmark_confidence: float
    minimum_landmark_visibility: float


class RaisedHandRecognizer:
    """Evaluate wrist height relative to the same body's corresponding shoulder."""

    capability = "body.raised_hands"

    def __init__(self, config: RaisedHandRecognizerConfig | None = None) -> None:
        self.config = config or RaisedHandRecognizerConfig()

    def recognize(self, entity: Entity, observation: Observation, *,
                  stream_id: str | None = None) -> RaisedHandRecognitionResult:
        if entity.entity_type not in {EntityType.BODY, EntityType.PERSON}:
            raise ValueError("RaisedHandRecognizer requires a body/person entity")
        if observation.entity_id != entity.entity_id:
            raise ValueError("RaisedHandRecognizer entity and observation IDs must match")

        topology = observation.landmark_topology
        coordinate_space = observation.attributes.get("coordinate_space")
        points: dict[str, Landmark] = {}
        duplicate_names = False
        for item in observation.landmarks:
            if item.name in points:
                duplicate_names = True
            points[item.name] = item

        topology_supported = topology == "pose_33" and not duplicate_names
        coordinate_supported = coordinate_space == "normalized_image"
        left = self._recognize_side("left", points, topology_supported, coordinate_supported)
        right = self._recognize_side("right", points, topology_supported, coordinate_supported)
        classification = _overall_classification(left.status, right.status)
        overall_status = (RaisedHandStatus.UNKNOWN if classification == RaisedHandClassification.UNKNOWN
                          else RaisedHandStatus.NO_MATCH if classification == RaisedHandClassification.NONE
                          else RaisedHandStatus.MATCH)
        condition_results = tuple(
            RaisedHandConditionResult(classification=candidate,
                                      status=_condition_status(candidate, left.status, right.status))
            for candidate in (RaisedHandClassification.LEFT, RaisedHandClassification.RIGHT,
                              RaisedHandClassification.BOTH, RaisedHandClassification.NONE)
        )
        return RaisedHandRecognitionResult(
            entity_id=entity.entity_id, tracking_id=entity.tracking_id, stream_id=stream_id,
            left_hand=left, right_hand=right, classification=classification, status=overall_status,
            condition_results=condition_results, source=observation.source,
            topology_id=topology, coordinate_space=coordinate_space,
            minimum_landmark_confidence=self.config.minimum_landmark_confidence,
            minimum_landmark_visibility=self.config.minimum_landmark_visibility,
        )

    def _recognize_side(self, side: str, points: dict[str, Landmark], topology_supported: bool,
                        coordinate_supported: bool) -> RaisedHandSideResult:
        wrist_name, shoulder_name = f"{side}_wrist", f"{side}_shoulder"
        wrist_raw, shoulder_raw = points.get(wrist_name), points.get(shoulder_name)
        wrist = _evidence(wrist_name, wrist_raw)
        shoulder = _evidence(shoulder_name, shoulder_raw)
        reasons: list[RaisedHandUnknownReason] = []

        if not topology_supported:
            reasons.append(RaisedHandUnknownReason.UNSUPPORTED_TOPOLOGY)
        if not coordinate_supported:
            reasons.append(RaisedHandUnknownReason.UNSUPPORTED_COORDINATE_SPACE)
        for name, item in ((wrist_name, wrist_raw), (shoulder_name, shoulder_raw)):
            if item is None:
                reasons.append(RaisedHandUnknownReason.MISSING_LANDMARK)
                continue
            reasons.extend(self._landmark_reasons(item))

        difference = None
        if wrist_raw is not None and shoulder_raw is not None:
            if _valid_coordinate(wrist_raw.x) and _valid_coordinate(wrist_raw.y) and \
                    _valid_coordinate(shoulder_raw.x) and _valid_coordinate(shoulder_raw.y):
                difference = float(shoulder_raw.y) - float(wrist_raw.y)

        if reasons:
            return RaisedHandSideResult(status=RaisedHandStatus.UNKNOWN, wrist=wrist, shoulder=shoulder,
                                        vertical_difference=difference,
                                        minimum_vertical_margin=self.config.minimum_vertical_margin,
                                        reason_codes=tuple(dict.fromkeys(reasons)))
        assert difference is not None
        status = (RaisedHandStatus.MATCH if difference >= self.config.minimum_vertical_margin
                  else RaisedHandStatus.NO_MATCH)
        return RaisedHandSideResult(status=status, wrist=wrist, shoulder=shoulder,
                                    vertical_difference=difference,
                                    minimum_vertical_margin=self.config.minimum_vertical_margin)

    def _landmark_reasons(self, item: Landmark) -> list[RaisedHandUnknownReason]:
        reasons: list[RaisedHandUnknownReason] = []
        if not all(_valid_coordinate(value) for value in (item.x, item.y)):
            reasons.append(RaisedHandUnknownReason.INVALID_COORDINATE)
        qualities = []
        if item.confidence is not None:
            qualities.append((item.confidence, self.config.minimum_landmark_confidence,
                              RaisedHandUnknownReason.LOW_CONFIDENCE))
        if item.visibility is not None:
            qualities.append((item.visibility, self.config.minimum_landmark_visibility,
                              RaisedHandUnknownReason.LOW_VISIBILITY))
        if not qualities:
            reasons.append(RaisedHandUnknownReason.MISSING_QUALITY)
        for value, threshold, reason in qualities:
            if not _valid_unit_value(value):
                reasons.append(RaisedHandUnknownReason.INVALID_QUALITY)
            elif value < threshold:
                reasons.append(reason)
        return reasons


class RaisedHandRecognitionJSONL:
    """Append actual per-body recognition results from standardized scenes."""

    def __init__(self, output: TextIO) -> None:
        self._output = output

    def record_scene(self, frame_number: int, scene: SceneState) -> None:
        entities = {entity.entity_id: entity for entity in scene.entities}
        for observation in scene.observations:
            entity = entities.get(observation.entity_id)
            result = observation.attributes.get("raised_hand_recognition")
            if (entity is None or entity.entity_type not in {EntityType.BODY, EntityType.PERSON}
                    or not isinstance(result, dict)):
                continue
            record = {
                "frame_number": frame_number,
                "timestamp": scene.timestamp,
                "entity_id": entity.entity_id,
                "tracking_id": entity.tracking_id,
                "result": result,
            }
            self._output.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def _evidence(name: str, item: Landmark | None) -> EvaluatedLandmark | None:
    if item is None:
        return None
    return EvaluatedLandmark(
        name=name, topology_index=POSE_33_ORDER.index(name), x=_finite_or_none(item.x),
        y=_finite_or_none(item.y), z=_finite_or_none(item.z),
        confidence=_finite_or_none(item.confidence), visibility=_finite_or_none(item.visibility),
        presence=_finite_or_none(item.presence),
        valid=(_valid_coordinate(item.x) and _valid_coordinate(item.y)
               and all(_valid_unit_value(value) for value in (item.confidence, item.visibility)
                       if value is not None)),
    )


def _valid_coordinate(value) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1
    except (TypeError, ValueError):
        return False


def _valid_unit_value(value) -> bool:
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1
    except (TypeError, ValueError):
        return False


def _finite_or_none(value):
    try:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _overall_classification(left: RaisedHandStatus, right: RaisedHandStatus) -> RaisedHandClassification:
    if RaisedHandStatus.UNKNOWN in {left, right}:
        return RaisedHandClassification.UNKNOWN
    if left == RaisedHandStatus.MATCH and right == RaisedHandStatus.MATCH:
        return RaisedHandClassification.BOTH
    if left == RaisedHandStatus.MATCH:
        return RaisedHandClassification.LEFT
    if right == RaisedHandStatus.MATCH:
        return RaisedHandClassification.RIGHT
    return RaisedHandClassification.NONE


def _condition_status(candidate: RaisedHandClassification, left: RaisedHandStatus,
                      right: RaisedHandStatus) -> RaisedHandStatus:
    if candidate == RaisedHandClassification.LEFT:
        if left == RaisedHandStatus.NO_MATCH or right == RaisedHandStatus.MATCH:
            return RaisedHandStatus.NO_MATCH
        if left == RaisedHandStatus.MATCH and right == RaisedHandStatus.NO_MATCH:
            return RaisedHandStatus.MATCH
    elif candidate == RaisedHandClassification.RIGHT:
        if right == RaisedHandStatus.NO_MATCH or left == RaisedHandStatus.MATCH:
            return RaisedHandStatus.NO_MATCH
        if right == RaisedHandStatus.MATCH and left == RaisedHandStatus.NO_MATCH:
            return RaisedHandStatus.MATCH
    elif candidate == RaisedHandClassification.BOTH:
        if RaisedHandStatus.NO_MATCH in {left, right}:
            return RaisedHandStatus.NO_MATCH
        if left == right == RaisedHandStatus.MATCH:
            return RaisedHandStatus.MATCH
    elif candidate == RaisedHandClassification.NONE:
        if RaisedHandStatus.MATCH in {left, right}:
            return RaisedHandStatus.NO_MATCH
        if left == right == RaisedHandStatus.NO_MATCH:
            return RaisedHandStatus.MATCH
    return RaisedHandStatus.UNKNOWN

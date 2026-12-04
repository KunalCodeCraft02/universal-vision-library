"""Deterministic states for UVL ``hand_21`` normalized-image landmarks.

Image width/height are required for metric 2D geometry. x/y are converted
internally to source-image pixels, translated to the wrist, and distances are
normalized against wrist-to-middle-MCP palm length. Source landmarks and z are
left unchanged; z is not combined with the 2D measurements.
"""

from __future__ import annotations

from enum import StrEnum
import math
from typing import Mapping, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Observation


class FingerName(StrEnum):
    THUMB = "thumb"
    INDEX = "index"
    MIDDLE = "middle"
    RING = "ring"
    PINKY = "pinky"


class FingerState(StrEnum):
    EXTENDED = "EXTENDED"
    FOLDED = "FOLDED"
    UNKNOWN = "UNKNOWN"


class FingerUnknownReason(StrEnum):
    MISSING_LANDMARK = "MISSING_LANDMARK"
    INVALID_COORDINATE = "INVALID_COORDINATE"
    LOW_VISIBILITY = "LOW_VISIBILITY"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    DEGENERATE_VECTOR = "DEGENERATE_VECTOR"
    AMBIGUOUS_GEOMETRY = "AMBIGUOUS_GEOMETRY"
    UNSUPPORTED_TOPOLOGY = "UNSUPPORTED_TOPOLOGY"
    UNSUPPORTED_COORDINATE_SPACE = "UNSUPPORTED_COORDINATE_SPACE"
    UNSUPPORTED_IMAGE_DIMENSIONS = "UNSUPPORTED_IMAGE_DIMENSIONS"


class HandFeatureRecognizerConfig(BaseModel):
    """Fixed-degree and palm-relative thresholds; ambiguous values stay unknown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    minimum_landmark_confidence: float = Field(default=0.25, ge=0, le=1, allow_inf_nan=False)
    extended_joint_angle_degrees: float = Field(default=155, ge=90, le=180)
    folded_joint_angle_degrees: float = Field(default=125, ge=0, le=150)
    extended_chord_ratio: float = Field(default=0.88, ge=0.5, le=1)
    folded_chord_ratio: float = Field(default=0.76, ge=0.5, le=1)
    minimum_palm_scale: float = Field(default=0.015, gt=0, le=1)
    thumb_extended_palm_ratio: float = Field(default=0.62, gt=0, le=2)
    thumb_folded_palm_ratio: float = Field(default=0.48, gt=0, le=2)

    @model_validator(mode="after")
    def validate_threshold_order(self) -> "HandFeatureRecognizerConfig":
        if self.folded_joint_angle_degrees >= self.extended_joint_angle_degrees:
            raise ValueError("folded_joint_angle_degrees must be below extended_joint_angle_degrees")
        if self.folded_chord_ratio >= self.extended_chord_ratio:
            raise ValueError("folded_chord_ratio must be below extended_chord_ratio")
        if self.thumb_folded_palm_ratio >= self.thumb_extended_palm_ratio:
            raise ValueError("thumb_folded_palm_ratio must be below thumb_extended_palm_ratio")
        return self


class HandFeatureRecognitionResult(BaseModel):
    """Immutable per-hand result. Angles are internal 2D joint angles in degrees."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity_id: str
    tracking_id: str | None = None
    handedness: str | None = None
    handedness_confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    observation_confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    finger_states: Mapping[FingerName, FingerState]
    joint_angles: Mapping[str, float | None]
    geometry_quality: Mapping[str, str]
    missing_landmarks: tuple[str, ...] = ()
    invalid_landmarks: tuple[str, ...] = ()
    source: str
    topology_id: str | None
    supported_topology: bool
    coordinate_space: str | None
    image_dimensions: tuple[int, int] | None = None
    geometry_coordinate_space: str | None = None
    per_landmark_confidence_available: bool
    diagnostics: Mapping[str, Any] | None = None


# Numeric mapping is intentionally declared here instead of inferred from names.
# It matches both inspected UVL MediaPipe adapters' emitted landmark tuples.
HAND_21_ORDER = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)


class HandFeatureRecognizer:
    """Recognize five individual finger states from a standardized hand observation."""

    capability = "hands.finger_states"

    def __init__(self, config: HandFeatureRecognizerConfig | None = None) -> None:
        self.config = config or HandFeatureRecognizerConfig()

    def recognize(self, entity: Entity, observation: Observation, *,
                  image_size: tuple[int, int] | None = None,
                  include_diagnostics: bool = False) -> HandFeatureRecognitionResult:
        if entity.entity_type != EntityType.HAND:
            raise ValueError("HandFeatureRecognizer requires a hand entity")
        attrs = observation.attributes
        handedness_value = attrs.get("handedness")
        normalized_handedness = handedness_value.strip().casefold() if isinstance(handedness_value, str) else None
        handedness = normalized_handedness if normalized_handedness in {"left", "right"} else None
        handedness_confidence = attrs.get("handedness_confidence")
        topology = observation.landmark_topology
        coordinate_space = attrs.get("coordinate_space")
        dimensions_valid = _valid_image_size(image_size)
        image_dimensions = (int(image_size[0]), int(image_size[1])) if dimensions_valid else None
        states = {finger: FingerState.UNKNOWN for finger in FingerName}
        angles: dict[str, float | None] = {}
        quality: dict[str, str] = {finger.value: "unsupported_topology" for finger in FingerName}
        names = tuple(item.name for item in observation.landmarks)
        positions = [HAND_21_ORDER.index(name) for name in names if name in HAND_21_ORDER]
        supported = (topology == "hand_21" and len(positions) == len(names)
                     and len(positions) == len(set(positions))
                     and positions == sorted(positions))
        missing: tuple[str, ...] = ()
        invalid: tuple[str, ...] = ()
        confidence_available = any(item.confidence is not None for item in observation.landmarks)
        diagnostics: dict[str, Any] = {}
        if supported and coordinate_space == "normalized_image" and dimensions_valid:
            present = {item.name: item for item in observation.landmarks}
            missing = tuple(name for name in HAND_21_ORDER if name not in present)
            invalid_names = []
            points: dict[str, tuple[float, float]] = {}
            for name, landmark in present.items():
                if not (math.isfinite(landmark.x) and math.isfinite(landmark.y)):
                    invalid_names.append(name)
                elif landmark.confidence is not None and landmark.confidence < self.config.minimum_landmark_confidence:
                    invalid_names.append(name)
                else:
                    points[name] = (landmark.x, landmark.y)
            invalid = tuple(sorted(invalid_names))
            width, height = image_dimensions
            wrist = points.get("wrist")
            geometry_points = ({name: (point[0] * width - wrist[0] * width,
                                       point[1] * height - wrist[1] * height)
                                for name, point in points.items()} if wrist is not None else {})
            palm_scale = _distance(geometry_points.get("wrist"), geometry_points.get("middle_mcp"))
            minimum_palm_scale_pixels = self.config.minimum_palm_scale * math.sqrt(width * height)
            if palm_scale is not None and palm_scale >= minimum_palm_scale_pixels:
                for finger in FingerName:
                    state, finger_angles, quality_value, measurements = self._classify(
                        finger, geometry_points, palm_scale)
                    states[finger] = state
                    angles.update(finger_angles)
                    quality[finger.value] = quality_value
                    if include_diagnostics:
                        diagnostics[finger.value] = self._diagnostic(
                            finger, states[finger], quality_value, points, present, angles,
                            palm_scale, topology, coordinate_space, image_dimensions,
                            measurements, minimum_palm_scale_pixels,
                        )
            else:
                missing = tuple(dict.fromkeys((*missing, "palm_scale:wrist-middle_mcp")))
                quality = {finger.value: "degenerate_palm_scale" for finger in FingerName}
                if include_diagnostics:
                    for finger in FingerName:
                        diagnostics[finger.value] = self._diagnostic(
                            finger, FingerState.UNKNOWN, "degenerate_palm_scale", points,
                            present, angles, palm_scale, topology, coordinate_space,
                            image_dimensions, {}, minimum_palm_scale_pixels,
                        )
        elif supported and coordinate_space != "normalized_image":
            quality = {finger.value: "invalid_coordinate_space" for finger in FingerName}
            invalid = (f"coordinate_space:{coordinate_space!r}",)
        elif supported:
            quality = {finger.value: "unsupported_image_dimensions" for finger in FingerName}
            invalid = (f"image_dimensions:{image_size!r}",)
        if include_diagnostics and not diagnostics:
            for finger in FingerName:
                diagnostics[finger.value] = self._diagnostic(
                    finger, FingerState.UNKNOWN,
                    "unsupported_topology" if not supported else (
                        "invalid_coordinate_space" if coordinate_space != "normalized_image"
                        else "unsupported_image_dimensions"),
                    {}, {item.name: item for item in observation.landmarks}, angles,
                    None, topology, coordinate_space, image_dimensions, {}, None,
                )
        return HandFeatureRecognitionResult(
            entity_id=entity.entity_id, tracking_id=entity.tracking_id,
            handedness=handedness, handedness_confidence=handedness_confidence,
            observation_confidence=observation.confidence,
            finger_states=states, joint_angles=angles,
            geometry_quality=quality, missing_landmarks=missing, invalid_landmarks=invalid,
            source=observation.source, topology_id=topology, supported_topology=supported,
            coordinate_space=coordinate_space,
            image_dimensions=image_dimensions,
            geometry_coordinate_space=("pixel_xy_local_wrist"
                                        if supported and coordinate_space == "normalized_image" and dimensions_valid
                                        else None),
            per_landmark_confidence_available=confidence_available,
            diagnostics=diagnostics if include_diagnostics else None,
        )

    def _diagnostic(self, finger, state, quality, points, landmarks, angles,
                    palm_scale, topology, coordinate_space, image_dimensions,
                    measurements, minimum_palm_scale_pixels) -> dict[str, Any]:
        finger_names = (("thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip") if finger == FingerName.THUMB else
                        tuple(f"{finger.value}_{part}" for part in ("mcp", "pip", "dip", "tip")))
        names = tuple(dict.fromkeys(("wrist", "middle_mcp", *finger_names)))
        selected = {}
        reasons: list[str] = []
        for name in names:
            item = landmarks.get(name)
            if item is None:
                if quality not in {"unsupported_topology", "invalid_coordinate_space", "unsupported_image_dimensions"}:
                    reasons.append(FingerUnknownReason.MISSING_LANDMARK.value)
                selected[name] = {"index": HAND_21_ORDER.index(name), "valid": False}
                continue
            valid = (math.isfinite(item.x) and math.isfinite(item.y)
                     and (item.confidence is None
                          or item.confidence >= self.config.minimum_landmark_confidence))
            selected[name] = {
                "index": HAND_21_ORDER.index(name), "x": item.x, "y": item.y,
                "z": item.z, "confidence": item.confidence,
                "visibility": item.visibility, "presence": item.presence,
                "valid": valid,
            }
            if not valid and quality not in {"unsupported_topology", "invalid_coordinate_space", "unsupported_image_dimensions"}:
                if not (math.isfinite(item.x) and math.isfinite(item.y)):
                    reasons.append(FingerUnknownReason.INVALID_COORDINATE.value)
                elif item.confidence is not None and item.confidence < self.config.minimum_landmark_confidence:
                    reasons.append(FingerUnknownReason.LOW_CONFIDENCE.value)
                else:
                    reasons.append(FingerUnknownReason.INVALID_COORDINATE.value)

        prefix = finger.value
        finger_angles = {key: value for key, value in angles.items() if key.startswith(prefix + ".")}
        distances = dict(measurements.get("segment_lengths", {}))
        ratios = dict(measurements.get("palm_relative_ratios", {}))
        if palm_scale is not None:
            ratios["palm_scale_wrist_to_middle_mcp"] = 1.0
            distances["wrist:middle_mcp_palm_scale"] = palm_scale
        if finger == FingerName.THUMB and "thumb_tip" in points and "index_tip" in points:
            thumb_index = _distance(points["thumb_tip"], points["index_tip"])
            distances["thumb_tip:index_tip"] = thumb_index
            ratios["thumb_tip_to_index_tip_over_palm"] = (
                thumb_index / palm_scale if thumb_index is not None and palm_scale else None)
        if state == FingerState.UNKNOWN:
            if quality == "unsupported_topology":
                reasons.append(FingerUnknownReason.UNSUPPORTED_TOPOLOGY.value)
            elif quality == "invalid_coordinate_space":
                reasons.append(FingerUnknownReason.UNSUPPORTED_COORDINATE_SPACE.value)
            elif quality == "unsupported_image_dimensions":
                reasons.append(FingerUnknownReason.UNSUPPORTED_IMAGE_DIMENSIONS.value)
            elif quality == "degenerate_palm_scale":
                references = ("wrist", "middle_mcp")
                for name in references:
                    item = landmarks.get(name)
                    if item is None:
                        reasons.append(FingerUnknownReason.MISSING_LANDMARK.value)
                    elif name not in points:
                        if item.confidence is not None and item.confidence < self.config.minimum_landmark_confidence:
                            reasons.append(FingerUnknownReason.LOW_CONFIDENCE.value)
                        else:
                            reasons.append(FingerUnknownReason.INVALID_COORDINATE.value)
                if not reasons:
                    reasons.append(FingerUnknownReason.DEGENERATE_VECTOR.value)
            elif quality == "degenerate_joint_geometry":
                reasons.append(FingerUnknownReason.DEGENERATE_VECTOR.value)
            elif quality.startswith("ambiguous"):
                reasons.append(FingerUnknownReason.AMBIGUOUS_GEOMETRY.value)
        return {
            "state": state.value,
            "geometry_valid": (all(name in points for name in names)
                               and palm_scale is not None
                               and quality not in {"degenerate_joint_geometry", "degenerate_palm_scale",
                                                   "unsupported_topology", "invalid_coordinate_space"}),
            "geometry_quality": quality, "unknown_reasons": list(dict.fromkeys(reasons)),
            "topology_id": topology, "coordinate_space": coordinate_space,
            "image_dimensions": list(image_dimensions) if image_dimensions else None,
            "geometry_coordinate_space": ("pixel_xy_local_wrist" if image_dimensions
                                           and quality not in {"unsupported_topology", "invalid_coordinate_space",
                                                               "unsupported_image_dimensions"} else None),
            "minimum_palm_scale_pixels": minimum_palm_scale_pixels,
            "landmarks": selected, "joint_angles_degrees": finger_angles,
            "segment_lengths_image_pixels": distances, "palm_relative_ratios": ratios,
            "thresholds": self.config.model_dump(mode="json"),
        }

    def _classify(self, finger: FingerName, points: dict[str, tuple[float, float]], palm_scale: float):
        if finger == FingerName.THUMB:
            names = ("thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip")
            needed = names
            if any(name not in points for name in needed):
                return (FingerState.UNKNOWN, {"thumb.mcp": None, "thumb.ip": None},
                        "missing_or_low_confidence_landmark", {})
            cmc, mcp, ip, tip = (points[name] for name in names)
            mcp_angle = _angle(cmc, mcp, ip)
            ip_angle = _angle(mcp, ip, tip)
            angles = {"thumb.mcp": mcp_angle, "thumb.ip": ip_angle}
            spread = _distance(cmc, tip)
            lengths = [_distance(first, second) for first, second in zip((cmc, mcp, ip), (mcp, ip, tip))]
            measurements = {"segment_lengths": {
                f"{first}:{second}": length for (first, second), length in
                zip(zip(names, names[1:]), lengths)},
                "palm_relative_ratios": {
                    "thumb_cmc_tip_to_palm": spread / palm_scale if spread is not None else None}}
            measurements["segment_lengths"]["thumb_cmc:thumb_tip"] = spread
            if None in (mcp_angle, ip_angle, spread):
                return FingerState.UNKNOWN, angles, "degenerate_joint_geometry", measurements
            ratio = spread / palm_scale
            measurements["palm_relative_ratios"]["thumb_cmc_tip_to_palm"] = ratio
            if (mcp_angle >= self.config.extended_joint_angle_degrees
                    and ip_angle >= self.config.extended_joint_angle_degrees
                    and ratio >= self.config.thumb_extended_palm_ratio):
                return FingerState.EXTENDED, angles, "valid", measurements
            if (mcp_angle <= self.config.folded_joint_angle_degrees
                    or ip_angle <= self.config.folded_joint_angle_degrees
                    or ratio <= self.config.thumb_folded_palm_ratio):
                return FingerState.FOLDED, angles, "valid", measurements
            return FingerState.UNKNOWN, angles, "ambiguous_thumb_geometry", measurements

        prefix = finger.value
        names = (f"{prefix}_mcp", f"{prefix}_pip", f"{prefix}_dip", f"{prefix}_tip")
        if any(name not in points for name in names):
            return (FingerState.UNKNOWN, {f"{prefix}.pip": None, f"{prefix}.dip": None},
                    "missing_or_low_confidence_landmark", {})
        mcp, pip, dip, tip = (points[name] for name in names)
        pip_angle, dip_angle = _angle(mcp, pip, dip), _angle(pip, dip, tip)
        angles = {f"{prefix}.pip": pip_angle, f"{prefix}.dip": dip_angle}
        lengths = [_distance(first, second) for first, second in zip((mcp, pip, dip), (pip, dip, tip))]
        chain = sum(length or 0.0 for length in lengths)
        chord = _distance(mcp, tip)
        measurements = {"segment_lengths": {
            f"{first}:{second}": length for (first, second), length in zip(zip(names, names[1:]), lengths)},
            "palm_relative_ratios": {"tip_chord_to_chain": chord / chain if chord is not None and chain > 1e-9 else None}}
        measurements["segment_lengths"][f"{names[0]}:{names[-1]}"] = chord
        if pip_angle is None or dip_angle is None or chord is None or chain <= 1e-9:
            return FingerState.UNKNOWN, angles, "degenerate_joint_geometry", measurements
        ratio = chord / chain
        if pip_angle >= self.config.extended_joint_angle_degrees and \
                dip_angle >= self.config.extended_joint_angle_degrees and ratio >= self.config.extended_chord_ratio:
            return FingerState.EXTENDED, angles, "valid", measurements
        if pip_angle <= self.config.folded_joint_angle_degrees or \
                dip_angle <= self.config.folded_joint_angle_degrees or ratio <= self.config.folded_chord_ratio:
            return FingerState.FOLDED, angles, "valid", measurements
        return FingerState.UNKNOWN, angles, "ambiguous_joint_geometry", measurements


def _distance(first, second) -> float | None:
    if first is None or second is None:
        return None
    distance = math.hypot(first[0] - second[0], first[1] - second[1])
    return distance if math.isfinite(distance) and distance > 1e-9 else None


def _valid_image_size(image_size: tuple[int, int] | None) -> bool:
    return (isinstance(image_size, tuple) and len(image_size) == 2
            and all(isinstance(value, int) and not isinstance(value, bool) and value > 0
                    for value in image_size))


def _angle(first, vertex, last) -> float | None:
    if first is None or vertex is None or last is None:
        return None
    a = (first[0] - vertex[0], first[1] - vertex[1])
    b = (last[0] - vertex[0], last[1] - vertex[1])
    lengths = math.hypot(*a) * math.hypot(*b)
    if not math.isfinite(lengths) or lengths <= 1e-12:
        return None
    cosine = max(-1.0, min(1.0, (a[0] * b[0] + a[1] * b[1]) / lengths))
    return math.degrees(math.acos(cosine))

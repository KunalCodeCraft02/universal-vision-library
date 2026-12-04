"""Deterministic static hand-pose recognition over UVL finger-state results."""

from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Mapping

from pydantic import BaseModel, ConfigDict, field_serializer, model_validator

from universal_vision.recognition.hand_features import (
    FingerName, FingerState, HandFeatureRecognitionResult,
)


class HandGesture(StrEnum):
    PEACE_SIGN = "PEACE_SIGN"
    POINTING = "POINTING"
    OPEN_PALM = "OPEN_PALM"


class GestureRecognitionStatus(StrEnum):
    MATCH = "MATCH"
    NO_MATCH = "NO_MATCH"
    UNKNOWN = "UNKNOWN"


class GestureUnknownReason(StrEnum):
    INSUFFICIENT_FEATURES = "INSUFFICIENT_FEATURES"
    UNSUPPORTED_TOPOLOGY = "UNSUPPORTED_TOPOLOGY"
    REQUIRED_STATE_UNKNOWN = "REQUIRED_STATE_UNKNOWN"
    REQUIRED_FINGER_MISSING = "REQUIRED_FINGER_MISSING"
    REQUIRED_STATE_MISMATCH = "REQUIRED_STATE_MISMATCH"


class HandGestureRecognitionResult(BaseModel):
    """Immutable decision and evidence for one hand and one gesture candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hand_id: str
    tracking_id: str | None = None
    stream_id: str | None = None
    handedness: str | None = None
    gesture: HandGesture
    status: GestureRecognitionStatus
    required_finger_states: Mapping[FingerName, FingerState]
    ignored_fingers: tuple[FingerName, ...]
    matched_conditions: tuple[str, ...] = ()
    unmet_conditions: tuple[str, ...] = ()
    reason: GestureUnknownReason | None = None
    source_feature_metadata: Mapping[str, object]

    @model_validator(mode="after")
    def validate_decision(self) -> "HandGestureRecognitionResult":
        if set(self.required_finger_states) & set(self.ignored_fingers):
            raise ValueError("A required finger cannot also be explicitly ignored")
        if self.status == GestureRecognitionStatus.MATCH:
            if self.unmet_conditions or len(self.matched_conditions) != len(self.required_finger_states):
                raise ValueError("MATCH requires every required finger condition to match")
            if self.reason is not None:
                raise ValueError("MATCH cannot have an uncertainty or mismatch reason")
        elif self.status == GestureRecognitionStatus.UNKNOWN and self.reason is None:
            raise ValueError("UNKNOWN requires a reason")
        elif self.status == GestureRecognitionStatus.NO_MATCH and self.reason is None:
            raise ValueError("NO_MATCH requires a reason")
        object.__setattr__(self, "required_finger_states",
                           MappingProxyType(dict(self.required_finger_states)))
        object.__setattr__(self, "source_feature_metadata", _freeze(self.source_feature_metadata))
        return self

    @field_serializer("required_finger_states", "source_feature_metadata")
    def serialize_immutable_mappings(self, value):
        return _thaw(value)


_DEFINITIONS: Mapping[HandGesture, tuple[Mapping[FingerName, FingerState], tuple[FingerName, ...]]] = {
    HandGesture.PEACE_SIGN: (
        MappingProxyType({FingerName.INDEX: FingerState.EXTENDED,
                          FingerName.MIDDLE: FingerState.EXTENDED,
                          FingerName.RING: FingerState.FOLDED,
                          FingerName.PINKY: FingerState.FOLDED}),
        (FingerName.THUMB,),
    ),
    HandGesture.POINTING: (
        MappingProxyType({FingerName.INDEX: FingerState.EXTENDED,
                          FingerName.MIDDLE: FingerState.FOLDED,
                          FingerName.RING: FingerState.FOLDED,
                          FingerName.PINKY: FingerState.FOLDED}),
        (FingerName.THUMB,),
    ),
    HandGesture.OPEN_PALM: (
        MappingProxyType({finger: FingerState.EXTENDED for finger in FingerName}),
        (),
    ),
}


class HandGestureRecognizer:
    """Recognize three static patterns without revisiting landmark geometry."""

    capability = "hands.static_gestures"
    gestures = tuple(HandGesture)

    def recognize(self, features: HandFeatureRecognitionResult, gesture: HandGesture | str,
                   *, stream_id: str | None = None) -> HandGestureRecognitionResult:
        gesture = HandGesture(gesture)
        required, ignored = _DEFINITIONS[gesture]
        matched: list[str] = []
        unmet: list[str] = []
        missing: list[str] = []
        unknown: list[str] = []
        states = features.finger_states

        if not features.supported_topology or features.topology_id != "hand_21":
            status = GestureRecognitionStatus.UNKNOWN
            reason = GestureUnknownReason.UNSUPPORTED_TOPOLOGY
            unmet.extend(f"{finger.value}={expected.value} (unsupported topology)"
                         for finger, expected in required.items())
        else:
            for finger, expected in required.items():
                actual = states.get(finger, states.get(finger.value))
                if actual is None:
                    missing.append(finger.value)
                    unmet.append(f"{finger.value}={expected.value} (missing)")
                elif actual == FingerState.UNKNOWN or actual == FingerState.UNKNOWN.value:
                    unknown.append(finger.value)
                    unmet.append(f"{finger.value}={expected.value} (observed UNKNOWN)")
                elif actual == expected or actual == expected.value:
                    matched.append(f"{finger.value}={expected.value}")
                else:
                    unmet.append(f"{finger.value}={expected.value} (observed {actual})")

            if any("observed " in item and "UNKNOWN" not in item for item in unmet):
                status = GestureRecognitionStatus.NO_MATCH
                reason = GestureUnknownReason.REQUIRED_STATE_MISMATCH
            elif missing:
                status = GestureRecognitionStatus.UNKNOWN
                reason = GestureUnknownReason.REQUIRED_FINGER_MISSING
            elif unknown:
                status = GestureRecognitionStatus.UNKNOWN
                reason = GestureUnknownReason.REQUIRED_STATE_UNKNOWN
            elif unmet:
                status = GestureRecognitionStatus.UNKNOWN
                reason = GestureUnknownReason.INSUFFICIENT_FEATURES
            else:
                status = GestureRecognitionStatus.MATCH
                reason = None

        return HandGestureRecognitionResult(
            hand_id=features.entity_id, tracking_id=features.tracking_id,
            stream_id=stream_id, handedness=features.handedness,
            gesture=gesture, status=status,
            required_finger_states=dict(required), ignored_fingers=ignored,
            matched_conditions=tuple(matched), unmet_conditions=tuple(unmet), reason=reason,
            source_feature_metadata={
                "source": features.source,
                "topology_id": features.topology_id,
                "supported_topology": features.supported_topology,
                "coordinate_space": features.coordinate_space,
                "image_dimensions": features.image_dimensions,
                "handedness_confidence": features.handedness_confidence,
                "observation_confidence": features.observation_confidence,
                "per_landmark_confidence_available": features.per_landmark_confidence_available,
                "geometry_quality": dict(features.geometry_quality),
                "finger_states": {key.value if isinstance(key, FingerName) else str(key):
                                  value.value if isinstance(value, FingerState) else str(value)
                                  for key, value in states.items()},
            },
        )


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value):
    if isinstance(value, Mapping):
        return {key.value if isinstance(key, Enum) else key: _thaw(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value

"""Temporal transitions over UVL's existing raised-hand pose decisions."""
from __future__ import annotations

from enum import StrEnum
import json
import math
from typing import Iterable, TextIO

from collections.abc import Mapping
from types import MappingProxyType
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from universal_vision.recognition.raised_hands import RaisedHandRecognitionResult, RaisedHandStatus


class PoseActionState(StrEnum):
    NO_MATCH = "NO_MATCH"
    MATCH = "MATCH"
    UNKNOWN = "UNKNOWN"


class PoseActionSide(StrEnum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"


class PoseActionEventType(StrEnum):
    RAISING_HAND = "RAISING_HAND"
    LOWERING_HAND = "LOWERING_HAND"
    ACTION_INTERRUPTED = "ACTION_INTERRUPTED"


class PoseActionInterruptionReason(StrEnum):
    UNKNOWN_OBSERVATION = "UNKNOWN_OBSERVATION"
    PERSON_NOT_DETECTED = "PERSON_NOT_DETECTED"
    MISSING_TRACKING_ID = "MISSING_TRACKING_ID"
    MISSING_STREAM_ID = "MISSING_STREAM_ID"
    TRACKING_ID_COLLISION = "TRACKING_ID_COLLISION"
    TIMESTAMP_DISCONTINUITY = "TIMESTAMP_DISCONTINUITY"
    DUPLICATE_TIMESTAMP = "DUPLICATE_TIMESTAMP"
    OUT_OF_ORDER_TIMESTAMP = "OUT_OF_ORDER_TIMESTAMP"
    STREAM_ENDED = "STREAM_ENDED"
    EXPLICIT_RESET = "EXPLICIT_RESET"


class TemporalPoseActionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = Field(default=True, strict=True)
    minimum_consecutive_observations: int = Field(default=3, ge=1, le=1000, strict=True)
    maximum_observation_gap_seconds: float = Field(default=0.5, gt=0, le=3600, allow_inf_nan=False, strict=True)


class TemporalPoseActionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    event_type: PoseActionEventType
    entity_id: str
    side: PoseActionSide
    stream_id: str | None = None
    tracking_id: str | None = None
    previous_stable_state: PoseActionState | None = None
    new_stable_state: PoseActionState | None = None
    last_stable_state: PoseActionState | None = None
    candidate_transition_timestamp: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    confirmation_timestamp: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    pending_candidate: PoseActionState | None = None
    reason_code: PoseActionInterruptionReason | None = None
    source_metadata: Mapping[str, object] = Field(default_factory=dict)

    @field_validator("source_metadata", mode="before")
    @classmethod
    def freeze_metadata(cls, value):
        return MappingProxyType(dict(value))

    @field_serializer("source_metadata")
    def serialize_metadata(self, value):
        return dict(value)


class TemporalPoseActionSideResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    side: PoseActionSide
    current_stable_state: PoseActionState | None = None
    pending_candidate: PoseActionState | None = None
    consecutive_observations: int = Field(default=0, ge=0)
    last_reliable_observation_timestamp: float | None = None
    last_confirmed_transition: TemporalPoseActionEvent | None = None
    interruption_reason: PoseActionInterruptionReason | None = None


class TemporalPoseActionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    entity_id: str
    tracking_id: str | None = None
    stream_id: str | None = None
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    left: TemporalPoseActionSideResult
    right: TemporalPoseActionSideResult
    events: tuple[TemporalPoseActionEvent, ...] = ()


class TemporalPoseActionFrameResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    results: tuple[TemporalPoseActionResult, ...] = ()
    events: tuple[TemporalPoseActionEvent, ...] = ()


class _SideState:
    def __init__(self):
        self.current = None
        self.pending = None
        self.count = 0
        self.pending_since = None
        self.last_reliable = None
        self.last_transition = None
        self.interruption = None


class _PersonState:
    def __init__(self, item, timestamp):
        self.entity_id, self.tracking_id, self.stream_id = item.entity_id, item.tracking_id, item.stream_id
        self.last_timestamp = timestamp
        self.sides = {PoseActionSide.LEFT: _SideState(), PoseActionSide.RIGHT: _SideState()}
        self.source = {}


class TemporalPoseActionRecognizer:
    capability = "body.temporal_pose_actions"

    def __init__(self, config: TemporalPoseActionConfig | None = None):
        self.config = config or TemporalPoseActionConfig()
        self._states = {}
        self._timestamps = {}

    def process_frame(self, timestamp: float, observations: Iterable[RaisedHandRecognitionResult], *, stream_id=None):
        if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("timestamp must be a non-negative finite number")
        timestamp = float(timestamp)
        if not self.config.enabled:
            return TemporalPoseActionFrameResult()
        items = tuple(observations)
        streams = {stream_id or item.stream_id for item in items if stream_id or item.stream_id}
        if stream_id:
            streams.add(stream_id)
        events, output, grouped = [], [], {}
        stateless = []
        for item in items:
            active_stream = stream_id or item.stream_id
            if not active_stream or not item.tracking_id:
                reason = PoseActionInterruptionReason.MISSING_STREAM_ID if not active_stream else PoseActionInterruptionReason.MISSING_TRACKING_ID
                stateless.append(self._snapshot_stateless(item, timestamp, active_stream, reason))
            else:
                grouped.setdefault((active_stream, item.tracking_id), []).append(item)
        invalid = {}
        for active_stream in streams:
            previous = self._timestamps.get(active_stream)
            if previous is not None and timestamp <= previous:
                reason = PoseActionInterruptionReason.DUPLICATE_TIMESTAMP if timestamp == previous else PoseActionInterruptionReason.OUT_OF_ORDER_TIMESTAMP
                invalid[active_stream] = reason
                for key in [k for k in self._states if k[0] == active_stream]:
                    state = self._states.pop(key)
                    events.extend(self._interrupt_state(state, timestamp, reason))
            else:
                self._timestamps[active_stream] = timestamp
        active_keys = {(s, t) for s, t in grouped if s not in invalid}
        for key in [k for k in self._states if k[0] in streams and k not in active_keys]:
            state = self._states.pop(key)
            events.extend(self._interrupt_state(state, timestamp, PoseActionInterruptionReason.PERSON_NOT_DETECTED))
        for (active_stream, track), candidates in grouped.items():
            if active_stream in invalid:
                output.extend(self._snapshot_stateless(i, timestamp, active_stream, invalid[active_stream]) for i in candidates)
                continue
            by_entity = {i.entity_id for i in candidates}
            key = (active_stream, track)
            if len(by_entity) != 1:
                state = self._states.pop(key, None)
                if state:
                    events.extend(self._interrupt_state(state, timestamp, PoseActionInterruptionReason.TRACKING_ID_COLLISION))
                output.extend(self._snapshot_stateless(i, timestamp, active_stream, PoseActionInterruptionReason.TRACKING_ID_COLLISION) for i in candidates)
                continue
            item = candidates[0]
            state = self._states.get(key)
            if state and timestamp - state.last_timestamp > self.config.maximum_observation_gap_seconds:
                events.extend(self._interrupt_state(state, timestamp, PoseActionInterruptionReason.TIMESTAMP_DISCONTINUITY))
                del self._states[key]
                state = None
            if state is None:
                state = self._states[key] = _PersonState(item, timestamp)
            state.last_timestamp, state.entity_id = timestamp, item.entity_id
            state.source = {"source": item.source, "topology_id": item.topology_id, "coordinate_space": item.coordinate_space}
            frame_events = []
            for side, source_side in ((PoseActionSide.LEFT, item.left_hand), (PoseActionSide.RIGHT, item.right_hand)):
                ss = state.sides[side]
                status = source_side.status
                if status == RaisedHandStatus.UNKNOWN:
                    if ss.current is not None or ss.pending is not None:
                        event = self._event(state, side, PoseActionEventType.ACTION_INTERRUPTED, timestamp,
                            last=ss.current, pending=ss.pending, reason=PoseActionInterruptionReason.UNKNOWN_OBSERVATION)
                        events.append(event); frame_events.append(event)
                    ss.current = ss.pending = None; ss.count = 0; ss.pending_since = ss.last_reliable = None
                    ss.interruption = PoseActionInterruptionReason.UNKNOWN_OBSERVATION
                    continue
                ss.interruption = None
                candidate = PoseActionState(status.value)
                ss.last_reliable = timestamp
                if ss.current is None:
                    self._confirm_candidate(ss, candidate, timestamp)
                    if ss.count >= self.config.minimum_consecutive_observations:
                        ss.current, ss.pending, ss.pending_since, ss.count = candidate, None, None, 0
                    continue
                if candidate == ss.current:
                    ss.pending = None; ss.pending_since = None; ss.count = 0
                    continue
                if ss.pending != candidate:
                    ss.pending, ss.pending_since, ss.count = candidate, timestamp, 1
                else:
                    ss.count += 1
                if ss.count >= self.config.minimum_consecutive_observations:
                    previous, start = ss.current, ss.pending_since
                    ss.current, ss.pending, ss.pending_since, ss.count = candidate, None, None, 0
                    kind = PoseActionEventType.RAISING_HAND if candidate == PoseActionState.MATCH else PoseActionEventType.LOWERING_HAND
                    event = self._event(state, side, kind, timestamp, previous=previous, new=candidate,
                                        candidate=start, confirmed=timestamp)
                    ss.last_transition = event; events.append(event); frame_events.append(event)
            output.append(self._snapshot(state, timestamp, frame_events))
        return TemporalPoseActionFrameResult(results=tuple(stateless + output), events=tuple(events))

    @staticmethod
    def _confirm_candidate(side, candidate, timestamp):
        if side.pending != candidate:
            side.pending, side.pending_since, side.count = candidate, timestamp, 1
        else:
            side.count += 1

    def _event(self, state, side, kind, timestamp, *, last=None, pending=None, reason=None, previous=None, new=None, candidate=None, confirmed=None):
        return TemporalPoseActionEvent(event_type=kind, entity_id=state.entity_id, side=side,
            tracking_id=state.tracking_id, stream_id=state.stream_id, timestamp=timestamp,
            previous_stable_state=previous, new_stable_state=new, last_stable_state=last, pending_candidate=pending,
            candidate_transition_timestamp=candidate, confirmation_timestamp=confirmed, reason_code=reason,
            source_metadata=state.source)

    def _snapshot(self, state, timestamp, events):
        sides = {}
        for side, ss in state.sides.items():
            sides[side.value.lower()] = TemporalPoseActionSideResult(side=side, current_stable_state=ss.current,
                pending_candidate=ss.pending, consecutive_observations=ss.count,
                last_reliable_observation_timestamp=ss.last_reliable,last_confirmed_transition=ss.last_transition,
                interruption_reason=ss.interruption)
        return TemporalPoseActionResult(entity_id=state.entity_id, tracking_id=state.tracking_id,
            stream_id=state.stream_id,timestamp=timestamp,left=sides['left'],right=sides['right'],events=tuple(events))

    def _snapshot_stateless(self,item,timestamp,stream,reason):
        return TemporalPoseActionResult(entity_id=item.entity_id,tracking_id=item.tracking_id,stream_id=stream,timestamp=timestamp,
            left=TemporalPoseActionSideResult(side=PoseActionSide.LEFT,interruption_reason=reason),
            right=TemporalPoseActionSideResult(side=PoseActionSide.RIGHT,interruption_reason=reason))

    def _interrupt_state(self,state,timestamp,reason):
        return [self._event(state, side, PoseActionEventType.ACTION_INTERRUPTED,timestamp,last=ss.current,pending=ss.pending,reason=reason)
                for side,ss in state.sides.items() if ss.current is not None or ss.pending is not None]

    def reset_stream(self,stream_id,*,timestamp=None,reason=PoseActionInterruptionReason.EXPLICIT_RESET):
        result=[]
        for key in [k for k in self._states if k[0]==stream_id]:
            state = self._states.pop(key)
            result.extend(self._interrupt_state(state, timestamp if timestamp is not None else state.last_timestamp, reason))
        self._timestamps.pop(stream_id,None)
        return tuple(result)

    def finish_stream(self,stream_id,*,timestamp=None):
        return self.reset_stream(stream_id,timestamp=timestamp,reason=PoseActionInterruptionReason.STREAM_ENDED)

    def finish(self):
        result=[]
        for stream in tuple(self._timestamps): result.extend(self.finish_stream(stream))
        return tuple(result)


class TemporalPoseActionJSONL:
    def __init__(self, output: TextIO): self.output=output
    def record_frame(self, frame_number, result):
        self.output.write(json.dumps({"record_type":"snapshot","frame_number":frame_number,"result":result.model_dump(mode="json")},allow_nan=False,separators=(",",":"))+"\n")
    def record_event(self,event):
        self.output.write(json.dumps({"record_type":"event","event":event.model_dump(mode="json")},allow_nan=False,separators=(",",":"))+"\n")

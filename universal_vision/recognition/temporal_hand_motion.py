"""Provider independent temporal motion recognition over standardized hand_21 points."""
from __future__ import annotations

from collections import deque
from enum import StrEnum
import math
import json
from threading import Lock
from typing import TextIO
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from universal_vision.recognition.hand_features import HAND_21_ORDER
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Observation


class HandMotionState(StrEnum):
    UNKNOWN = "UNKNOWN"
    IDLE = "IDLE"
    COLLECTING_MOTION = "COLLECTING_MOTION"
    WAVE_CONFIRMED = "WAVE_CONFIRMED"
    INTERRUPTED = "INTERRUPTED"


class HandMotionEventType(StrEnum):
    WAVING_STARTED = "WAVING_STARTED"
    WAVING_ENDED = "WAVING_ENDED"
    WAVING_INTERRUPTED = "WAVING_INTERRUPTED"


class HandMotionInterruptReason(StrEnum):
    UNKNOWN_LANDMARKS = "UNKNOWN_LANDMARKS"
    HAND_DISAPPEARED = "HAND_DISAPPEARED"
    TRACKING_IDENTITY_LOST = "TRACKING_IDENTITY_LOST"
    TRACKING_ID_CHANGED = "TRACKING_ID_CHANGED"
    TRACKING_ID_COLLISION = "TRACKING_ID_COLLISION"
    MISSING_STREAM_ID = "MISSING_STREAM_ID"
    LARGE_TIMESTAMP_GAP = "LARGE_TIMESTAMP_GAP"
    DUPLICATE_TIMESTAMP = "DUPLICATE_TIMESTAMP"
    OUT_OF_ORDER_TIMESTAMP = "OUT_OF_ORDER_TIMESTAMP"
    STREAM_TERMINATED = "STREAM_TERMINATED"
    EXPLICIT_RESET = "EXPLICIT_RESET"


class TemporalHandMotionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    minimum_direction_reversals: int = Field(default=3, ge=2, le=100)
    minimum_normalized_lateral_amplitude: float = Field(default=0.5, gt=0, le=10, allow_inf_nan=False)
    observation_window_seconds: float = Field(default=1.5, gt=0, le=60, allow_inf_nan=False)
    maximum_observation_gap_seconds: float = Field(default=0.5, gt=0, le=60, allow_inf_nan=False)
    inactivity_timeout_seconds: float = Field(default=0.75, gt=0, le=60, allow_inf_nan=False)
    minimum_landmark_confidence: float = Field(default=0.25, ge=0, le=1, allow_inf_nan=False)
    @model_validator(mode="after")
    def timeout_fits_window(self):
        if self.inactivity_timeout_seconds > self.observation_window_seconds:
            raise ValueError("inactivity timeout must not exceed observation window")
        return self


class HandMotionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    event_type: HandMotionEventType
    action: str = "WAVING"
    handedness: str = "UNKNOWN"
    entity_id: str
    tracking_id: str | None = None
    stream_id: str | None = None
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    candidate_start_timestamp: float | None = None
    confirmation_timestamp: float | None = None
    wave_start_timestamp: float | None = None
    end_timestamp: float | None = None
    active_duration_seconds: float | None = None
    direction_reversal_count: int = 0
    measured_amplitude: float = 0
    reason_code: HandMotionInterruptReason | None = None
    observation_metadata: tuple[dict, ...] = ()


class HandMotionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    entity_id: str
    tracking_id: str | None = None
    stream_id: str | None = None
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    handedness: str = "UNKNOWN"
    state: HandMotionState
    current_lateral_position: float | None = None
    previous_movement_direction: int = 0
    recent_extremum: float | None = None
    direction_reversal_count: int = 0
    measured_amplitude: float = 0
    observation_quality: str = "unknown"
    motion_window_duration_seconds: float = 0
    events: tuple[HandMotionEvent, ...] = ()


class HandMotionFrameResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    results: tuple[HandMotionResult, ...] = ()
    events: tuple[HandMotionEvent, ...] = ()


class _Track:
    def __init__(self, entity, obs, stream, x, scale, hand):
        self.entity_id, self.tracking_id, self.stream_id = entity.entity_id, entity.tracking_id, stream
        self.last = obs.timestamp
        self.handedness = hand
        self.points = deque([(obs.timestamp, x)])
        self.direction = 0
        self.extremum = x
        self.turn_x = x
        self.reversals = deque()
        self.candidate_since = None
        self.scale = scale
        self.active_since = None
        self.last_motion = obs.timestamp
        self.quality_meta = ()
        self.amplitude = 0.0


class TemporalHandMotionRecognizer:
    capability = "hands.temporal_motion"
    supported_actions = ("WAVING",)
    def __init__(self, config: TemporalHandMotionConfig | None = None):
        self.config = config or TemporalHandMotionConfig()
        self._states: dict[tuple[str, str], _Track] = {}
        self._stream_timestamps: dict[str, float] = {}

    def process_frame(self, timestamp: float, observations: Iterable[tuple[Entity, Observation]], *, stream_id: str | None = None) -> HandMotionFrameResult:
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("timestamp must be a finite non-negative number")
        timestamp = float(timestamp)
        pairs = [(e, o) for e, o in observations if e.entity_type == EntityType.HAND]
        streams = {stream_id or str(o.attributes.get("stream_id") or "") for _, o in pairs}
        if stream_id:
            streams.add(stream_id)
        events, results, seen = [], [], set()
        invalid_streams = {}
        for stream in streams:
            if not stream:
                continue
            previous = self._stream_timestamps.get(stream)
            if previous is not None and timestamp <= previous:
                reason = HandMotionInterruptReason.DUPLICATE_TIMESTAMP if timestamp == previous else HandMotionInterruptReason.OUT_OF_ORDER_TIMESTAMP
                invalid_streams[stream] = reason
                for key in [k for k in self._states if k[0] == stream]:
                    state = self._states.pop(key)
                    self._record_interruption(events, state, timestamp, reason)
            else:
                self._stream_timestamps[stream] = timestamp
        groups = {}
        for entity, obs in pairs:
            active_stream = stream_id or str(obs.attributes.get("stream_id") or "")
            track = entity.tracking_id
            if not active_stream or not track:
                reason = (HandMotionInterruptReason.MISSING_STREAM_ID if not active_stream
                          else HandMotionInterruptReason.TRACKING_IDENTITY_LOST)
                for old_key in [k for k in self._states if (not active_stream or k[0] == active_stream)
                                and (not track or k[1] == track)]:
                    self._record_interruption(events, self._states.pop(old_key), timestamp, reason)
                results.append(self._unknown(entity, timestamp, active_stream or None,
                    reason))
                continue
            groups.setdefault((active_stream, track), []).append((entity, obs))
        for key, candidates in groups.items():
            stream, track = key
            if stream in invalid_streams:
                continue
            if len({entity.entity_id for entity, _ in candidates}) > 1:
                state = self._states.pop(key, None)
                if state:
                    self._record_interruption(events, state, timestamp, HandMotionInterruptReason.TRACKING_ID_COLLISION)
                continue
            entity, obs = candidates[0]
            seen.add(key)
            for old_key in [k for k, previous_state in self._states.items()
                            if k[0] == stream and k[1] != track
                            and previous_state.entity_id == entity.entity_id]:
                previous_state = self._states.pop(old_key)
                self._record_interruption(events, previous_state, timestamp, HandMotionInterruptReason.TRACKING_ID_CHANGED)
            old = self._states.get(key)
            if old and timestamp - old.last > self.config.maximum_observation_gap_seconds:
                self._record_interruption(events, old, timestamp, HandMotionInterruptReason.LARGE_TIMESTAMP_GAP); del self._states[key]; old = None
            measured = _measure(obs, self.config.minimum_landmark_confidence)
            if measured is None:
                if old:
                    self._record_interruption(events, old, timestamp, HandMotionInterruptReason.UNKNOWN_LANDMARKS); del self._states[key]
                results.append(self._unknown(entity, timestamp, stream, HandMotionInterruptReason.UNKNOWN_LANDMARKS)); continue
            x, scale, hand = measured
            state = old or _Track(entity, obs, stream, x, scale, hand)
            state.entity_id, state.last = entity.entity_id, timestamp
            if hand != "UNKNOWN": state.handedness = hand
            state.points.append((timestamp, x))
            while state.points and timestamp - state.points[0][0] > self.config.observation_window_seconds: state.points.popleft()
            if (state.active_since is None and state.direction
                    and timestamp - state.last_motion >= self.config.inactivity_timeout_seconds):
                # A quiet interval breaks an unconfirmed trajectory baseline too.
                state.direction = 0
                state.extremum = x
                state.reversals.clear()
                state.candidate_since = None
            threshold = self.config.minimum_normalized_lateral_amplitude * scale
            delta = x - state.extremum
            direction = 1 if delta >= threshold else -1 if delta <= -threshold else 0
            if direction:
                if state.direction == 0:
                    state.direction = direction; state.extremum = x; state.turn_x = x
                    state.candidate_since = timestamp
                    state.last_motion = timestamp
                elif direction == state.direction:
                    state.extremum = x
                else:
                    # Confirm a turn only after crossing the full hysteresis excursion.
                    if abs(x - state.extremum) >= threshold:
                        state.reversals.append(timestamp); state.direction = direction; state.extremum = x
                        state.last_motion = timestamp

            while state.reversals and timestamp-state.reversals[0] > self.config.observation_window_seconds: state.reversals.popleft()
            if not state.reversals and timestamp - state.points[0][0] > self.config.observation_window_seconds:
                state.candidate_since = None
            amplitude = (max((p[1] for p in state.points), default=x)-min((p[1] for p in state.points), default=x))/max(scale, 1e-9)
            state.scale = scale
            state.amplitude = amplitude
            state.quality_meta = ({"source": obs.source, "topology": obs.landmark_topology,
                                   "coordinate_space": obs.attributes.get("coordinate_space"),
                                   "image_dimensions": obs.attributes.get("image_dimensions")},)
            local_events=[]
            if state.active_since is None and len(state.reversals) >= self.config.minimum_direction_reversals and amplitude >= self.config.minimum_normalized_lateral_amplitude:
                state.active_since = state.candidate_since if state.candidate_since is not None else state.points[0][0]
                local_events.append(self._event(state, HandMotionEventType.WAVING_STARTED, timestamp, None, candidate=state.active_since, confirmation=timestamp, amplitude=amplitude))
            elif state.active_since is not None and timestamp-state.last_motion >= self.config.inactivity_timeout_seconds:
                local_events.append(self._event(state, HandMotionEventType.WAVING_ENDED, timestamp, None, amplitude=amplitude))
                state.active_since=None; state.candidate_since=None; state.reversals.clear(); state.points.clear(); state.points.append((timestamp,x)); state.direction=0; state.extremum=x
            self._states[key]=state
            results.append(HandMotionResult(entity_id=entity.entity_id, tracking_id=track, stream_id=stream, timestamp=timestamp,
                handedness=state.handedness,state=HandMotionState.WAVE_CONFIRMED if state.active_since is not None else (HandMotionState.COLLECTING_MOTION if state.candidate_since is not None or state.reversals else HandMotionState.IDLE),
                current_lateral_position=x,previous_movement_direction=state.direction,recent_extremum=state.extremum,direction_reversal_count=len(state.reversals),measured_amplitude=amplitude,
                observation_quality="reliable",motion_window_duration_seconds=state.points[-1][0]-state.points[0][0],events=tuple(local_events)))
            events.extend(local_events)
        for key in [k for k in self._states if (not stream_id or k[0] == stream_id) and k not in seen and k[0] not in invalid_streams]:
            state = self._states.pop(key)
            self._record_interruption(events, state, timestamp, HandMotionInterruptReason.HAND_DISAPPEARED)
        return HandMotionFrameResult(results=tuple(results), events=tuple(events))

    def _record_interruption(self, events, state, timestamp, reason):
        if state.active_since is None and state.candidate_since is None:
            return
        events.append(self._event(state, HandMotionEventType.WAVING_INTERRUPTED, timestamp, reason,
                                  candidate=state.candidate_since))

    def _event(self, state, kind, timestamp, reason, *, candidate=None, confirmation=None, amplitude=None):
        return HandMotionEvent(event_type=kind, handedness=state.handedness, entity_id=state.entity_id,tracking_id=state.tracking_id,stream_id=state.stream_id,timestamp=timestamp,
            candidate_start_timestamp=candidate,confirmation_timestamp=confirmation,wave_start_timestamp=state.active_since if kind != HandMotionEventType.WAVING_STARTED else candidate,
            end_timestamp=timestamp if kind == HandMotionEventType.WAVING_ENDED else None,active_duration_seconds=max(0,timestamp-state.active_since) if kind == HandMotionEventType.WAVING_ENDED and state.active_since is not None else None,
            direction_reversal_count=len(state.reversals),measured_amplitude=amplitude if amplitude is not None else state.amplitude,reason_code=reason,
            observation_metadata=state.quality_meta)
    def _unknown(self, entity, timestamp, stream, reason):
        return HandMotionResult(entity_id=entity.entity_id,tracking_id=entity.tracking_id,stream_id=stream,timestamp=timestamp,handedness="UNKNOWN",state=HandMotionState.UNKNOWN,observation_quality=reason.value)
    def finish(self, stream_id: str | None = None):
        return self._interrupt(stream_id, HandMotionInterruptReason.STREAM_TERMINATED)
    def reset(self, stream_id: str | None = None):
        return self._interrupt(stream_id, HandMotionInterruptReason.EXPLICIT_RESET)
    def reset_stream(self, stream_id: str): return self.reset(stream_id)
    def _interrupt(self, stream_id, reason):
        events=[]
        for key in list(self._states):
            if stream_id is None or key[0] == stream_id:
                self._record_interruption(events, self._states.pop(key),
                                          self._stream_timestamps.get(key[0], 0), reason)
        if stream_id is None: self._stream_timestamps.clear()
        else: self._stream_timestamps.pop(stream_id,None)
        return tuple(events)


def _measure(observation, minimum_confidence):
    if observation.landmark_topology != "hand_21" or observation.attributes.get("coordinate_space") != "normalized_image": return None
    dimensions=observation.attributes.get("image_dimensions")
    if not (isinstance(dimensions,(tuple,list)) and len(dimensions)==2 and all(isinstance(v,int) and not isinstance(v,bool) and v>0 for v in dimensions)): return None
    width,height=dimensions
    points={item.name:item for item in observation.landmarks}
    if len(points)!=len(observation.landmarks): return None
    if set(points)!=set(HAND_21_ORDER): return None
    for p in points.values():
        if not math.isfinite(p.x) or not math.isfinite(p.y) or p.confidence is not None and p.confidence<minimum_confidence or p.visibility is not None and p.visibility<minimum_confidence or p.presence is not None and p.presence<minimum_confidence: return None
    def xy(name): return points[name].x*width,points[name].y*height
    wrist=xy("wrist"); index=xy("index_mcp"); pinky=xy("pinky_mcp"); middle=xy("middle_mcp")
    scale=math.dist(index,pinky)
    if not math.isfinite(scale) or scale<=0: return None
    anchor=((wrist[0]+index[0]+middle[0]+pinky[0])/4,(wrist[1]+index[1]+middle[1]+pinky[1])/4)
    handed=observation.attributes.get("handedness")
    handed=str(handed).upper() if isinstance(handed,str) and handed.upper() in {"LEFT","RIGHT"} else "UNKNOWN"
    return anchor[0],scale,handed


class TemporalHandMotionJSONL:
    """Thread safe JSONL writer for per-frame motion snapshots and lifecycle events."""
    def __init__(self, output: TextIO):
        self._output = output
        self._lock = Lock()
    def record_scene(self, frame_number: int, scene):
        for observation in scene.observations:
            result = observation.attributes.get("temporal_hand_motion")
            if isinstance(result, dict):
                self._write({"record_type":"snapshot", "frame_number":frame_number,
                             "timestamp":scene.timestamp, "result":result})
    def record_event(self, event):
        self._write({"record_type":"event", "event":event.model_dump(mode="json")})
    def _write(self, item):
        with self._lock:
            self._output.write(json.dumps(item, separators=(",",":"), allow_nan=False)+"\n")

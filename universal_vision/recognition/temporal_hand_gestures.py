"""Temporal recognition over UVL's existing per-frame static hand decisions."""

from __future__ import annotations

from enum import StrEnum
import math
from typing import Iterable, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from universal_vision.recognition.hand_gestures import (
    GestureRecognitionStatus, HandGesture, HandGestureRecognitionResult,
)


class TemporalGestureState(StrEnum):
    GESTURE = "GESTURE"
    NO_GESTURE = "NO_GESTURE"
    UNKNOWN = "UNKNOWN"


class TemporalGestureEventType(StrEnum):
    GESTURE_STARTED = "GESTURE_STARTED"
    GESTURE_HELD = "GESTURE_HELD"
    GESTURE_CHANGED = "GESTURE_CHANGED"
    GESTURE_ENDED = "GESTURE_ENDED"
    GESTURE_INTERRUPTED = "GESTURE_INTERRUPTED"


class TemporalInterruptionReason(StrEnum):
    UNKNOWN_OBSERVATION = "UNKNOWN_OBSERVATION"
    HAND_NOT_DETECTED = "HAND_NOT_DETECTED"
    MISSING_TRACKING_ID = "MISSING_TRACKING_ID"
    MISSING_STREAM_ID = "MISSING_STREAM_ID"
    TRACKING_ID_COLLISION = "TRACKING_ID_COLLISION"
    TIMESTAMP_DISCONTINUITY = "TIMESTAMP_DISCONTINUITY"
    DUPLICATE_TIMESTAMP = "DUPLICATE_TIMESTAMP"
    OUT_OF_ORDER_TIMESTAMP = "OUT_OF_ORDER_TIMESTAMP"
    STREAM_ENDED = "STREAM_ENDED"
    EXPLICIT_RESET = "EXPLICIT_RESET"


class TemporalHandGestureConfig(BaseModel):
    """Provisional deterministic settings; defaults are not accuracy-validated."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    minimum_consecutive_observations: int = Field(default=3, ge=1, le=1000)
    hold_duration_seconds: float = Field(default=1.0, gt=0.0, le=3600.0, allow_inf_nan=False)
    maximum_observation_gap_seconds: float = Field(default=0.5, gt=0.0, le=3600.0,
                                                    allow_inf_nan=False)


class TemporalHandGestureEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_type: TemporalGestureEventType
    hand_id: str
    tracking_id: str | None = None
    stream_id: str | None = None
    gesture: HandGesture | None = None
    previous_gesture: HandGesture | None = None
    new_gesture: HandGesture | None = None
    candidate_start_timestamp: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    confirmation_timestamp: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    hold_duration_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reason_code: TemporalInterruptionReason | None = None
    source_metadata: tuple[Mapping[str, object], ...] = ()

    @field_validator("source_metadata", mode="before")
    @classmethod
    def freeze_source_metadata(cls, value):
        return tuple(_freeze(item) for item in value)

    @field_serializer("source_metadata")
    def serialize_source_metadata(self, value):
        return [_thaw(item) for item in value]


class TemporalHandGestureResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    hand_id: str
    tracking_id: str | None = None
    stream_id: str | None = None
    timestamp: float = Field(ge=0, allow_inf_nan=False)
    state: TemporalGestureState
    recognized_gesture: HandGesture | None = None
    current_gesture: HandGesture | None = None
    previous_confirmed_gesture: HandGesture | None = None
    pending_candidate: HandGesture | None = None
    consecutive_observations: int = Field(ge=0)
    pending_start_timestamp: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    minimum_consecutive_observations: int = Field(ge=1)
    stable: bool
    stable_start_timestamp: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    confirmation_timestamp: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    hold_duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    hold_event_emitted: bool
    interruption_reason: TemporalInterruptionReason | None = None
    source_gesture_results: tuple[HandGestureRecognitionResult, ...] = ()
    events: tuple[TemporalHandGestureEvent, ...] = ()


class TemporalHandGestureFrameResult(BaseModel):
    """Per-frame output, including interruption events for hands now absent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    results: tuple[TemporalHandGestureResult, ...] = ()
    events: tuple[TemporalHandGestureEvent, ...] = ()


class _State:
    def __init__(self, hand_id: str, tracking_id: str, stream_id: str, timestamp: float) -> None:
        self.hand_id = hand_id
        self.tracking_id = tracking_id
        self.stream_id = stream_id
        self.last_timestamp = timestamp
        self.current: HandGesture | None = None
        self.previous: HandGesture | None = None
        self.confirmed_at: float | None = None
        self.stable_since: float | None = None
        self.pending: HandGesture | None = None
        self.pending_since: float | None = None
        self.pending_count = 0
        self.hold_fired = False
        self.hold_seconds = 0.0
        self.source_metadata: tuple[Mapping[str, object], ...] = ()


class TemporalHandGestureRecognizer:
    """Debounce static gesture decisions independently by stream and track."""

    capability = "hands.temporal_gestures"
    supported_gestures = tuple(HandGesture)

    def __init__(self, config: TemporalHandGestureConfig | None = None) -> None:
        self.config = config or TemporalHandGestureConfig()
        self._states: dict[tuple[str, str], _State] = {}
        self._stream_timestamps: dict[str, float] = {}

    def process_frame(self, timestamp: float, observations: Iterable[HandGestureRecognitionResult], *,
                      stream_id: str | None = None) -> TemporalHandGestureFrameResult:
        if (not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool)
                or not math.isfinite(timestamp) or timestamp < 0):
            raise ValueError("timestamp must be a non-negative number")
        timestamp = float(timestamp)
        grouped: dict[tuple[str, str], list[HandGestureRecognitionResult]] = {}
        stateless_groups: dict[tuple[str | None, str | None, str],
                               tuple[TemporalInterruptionReason, list[HandGestureRecognitionResult]]] = {}
        events: list[TemporalHandGestureEvent] = []

        for item in observations:
            item_stream = stream_id or item.stream_id
            if not item_stream:
                stateless_groups.setdefault((None, None, item.hand_id),
                    (TemporalInterruptionReason.MISSING_STREAM_ID, []))[1].append(item)
                continue
            if not item.tracking_id:
                stateless_groups.setdefault((item_stream, None, item.hand_id),
                    (TemporalInterruptionReason.MISSING_TRACKING_ID, []))[1].append(item)
                continue
            grouped.setdefault((item_stream, item.tracking_id), []).append(item)

        stateless = [self._stateless_group(items, timestamp, reason, stream_id=key[0])
                     for key, (reason, items) in stateless_groups.items()]

        streams = {stream_id} if stream_id else {key[0] for key in grouped}
        invalid_streams: dict[str, TemporalInterruptionReason] = {}
        for active_stream in sorted(streams):
            previous = self._stream_timestamps.get(active_stream)
            if previous is not None and timestamp <= previous:
                reason = (TemporalInterruptionReason.DUPLICATE_TIMESTAMP if timestamp == previous
                          else TemporalInterruptionReason.OUT_OF_ORDER_TIMESTAMP)
                invalid_streams[active_stream] = reason
                for key in sorted(key for key in self._states if key[0] == active_stream):
                    state = self._states.pop(key)
                    events.append(self._event(state, TemporalGestureEventType.GESTURE_INTERRUPTED,
                                              timestamp, gesture=state.current, reason_code=reason,
                                              new_gesture=state.pending,
                                              source_metadata=state.source_metadata))
                continue
            self._stream_timestamps[active_stream] = timestamp

        valid_keys = {(stream, track) for stream, track in grouped
                      if stream not in invalid_streams and stream in self._stream_timestamps
                      and self._stream_timestamps[stream] == timestamp}
        for key in sorted(key for key in self._states if key[0] in streams and key not in valid_keys):
            state = self._states.pop(key)
            events.append(self._event(state, TemporalGestureEventType.GESTURE_INTERRUPTED,
                                      timestamp, gesture=state.current,
                                      new_gesture=state.pending,
                                      reason_code=TemporalInterruptionReason.HAND_NOT_DETECTED,
                                      source_metadata=state.source_metadata))

        results = list(stateless)
        for key in sorted(grouped):
            candidates = grouped[key]
            active_stream, tracking_id = key
            if active_stream in invalid_streams:
                # Invalid stream timestamp: report a diagnostic without allowing continuity.
                results.append(self._stateless_group(candidates, timestamp,
                    invalid_streams[active_stream], stream_id=active_stream))
                continue
            by_hand: dict[str, list[HandGestureRecognitionResult]] = {}
            for candidate in candidates:
                by_hand.setdefault(candidate.hand_id, []).append(candidate)
            if len(by_hand) > 1:
                state = self._states.pop(key, None)
                if state is not None:
                    event = self._event(state, TemporalGestureEventType.GESTURE_INTERRUPTED,
                                        timestamp, gesture=state.current,
                                        new_gesture=state.pending,
                                        reason_code=TemporalInterruptionReason.TRACKING_ID_COLLISION,
                                        source_metadata=state.source_metadata)
                    events.append(event)
                results.extend(self._stateless_group(items, timestamp,
                    TemporalInterruptionReason.TRACKING_ID_COLLISION, stream_id=active_stream)
                    for items in by_hand.values())
                continue
            state = self._states.get(key)
            if state is not None and timestamp - state.last_timestamp > self.config.maximum_observation_gap_seconds:
                events.append(self._event(state, TemporalGestureEventType.GESTURE_INTERRUPTED,
                                          timestamp, gesture=state.current,
                                          new_gesture=state.pending,
                                          reason_code=TemporalInterruptionReason.TIMESTAMP_DISCONTINUITY,
                                          source_metadata=state.source_metadata))
                del self._states[key]
                state = None
            if state is None:
                state = _State(candidates[0].hand_id, tracking_id, active_stream, timestamp)
                self._states[key] = state
            state.hand_id = candidates[0].hand_id
            state.last_timestamp = timestamp
            classification = _classify(candidates)
            frame_events: list[TemporalHandGestureEvent] = []
            interruption = None
            if classification is None:
                interruption = TemporalInterruptionReason.UNKNOWN_OBSERVATION
                if state.current is not None or state.pending is not None:
                    event = self._event(state, TemporalGestureEventType.GESTURE_INTERRUPTED,
                                        timestamp, gesture=state.current, reason_code=interruption,
                                        new_gesture=state.pending,
                                        source_metadata=state.source_metadata)
                    frame_events.append(event)
                    events.append(event)
                state.current = state.previous = state.pending = None
                state.pending_since = state.confirmed_at = state.stable_since = None
                state.pending_count = 0
                state.hold_fired = False
                state.hold_seconds = 0.0
            elif classification == "NO_GESTURE":
                if state.current is not None:
                    event = self._event(state, TemporalGestureEventType.GESTURE_ENDED, timestamp,
                                        gesture=state.current,
                                        hold_duration_seconds=state.hold_seconds,
                                        source_metadata=state.source_metadata)
                    frame_events.append(event)
                    events.append(event)
                state.previous = state.current
                state.current = state.pending = None
                state.pending_since = state.confirmed_at = state.stable_since = None
                state.pending_count = 0
                state.hold_fired = False
                state.hold_seconds = 0.0
            else:
                gesture = HandGesture(classification)
                if state.current == gesture and state.pending is not None:
                    # Returning to the previous confirmed gesture ends a pending transition;
                    # restart its hold clock so the alternate candidate is not counted.
                    state.pending = None
                    state.pending_since = None
                    state.pending_count = 0
                    state.confirmed_at = timestamp
                    state.stable_since = timestamp
                    state.hold_seconds = 0.0
                    state.hold_fired = False
                    state.source_metadata = _metadata(candidates)
                elif state.current == gesture and state.pending is None:
                    # A confirmed gesture accrues hold time only on strictly increasing observations.
                    state.hold_seconds = max(0.0, timestamp - (
                        state.confirmed_at if state.confirmed_at is not None else timestamp))
                    if (not state.hold_fired and
                            state.hold_seconds >= self.config.hold_duration_seconds):
                        event = self._event(state, TemporalGestureEventType.GESTURE_HELD, timestamp,
                                            gesture=gesture, hold_duration_seconds=state.hold_seconds,
                                            source_metadata=_metadata(candidates))
                        frame_events.append(event)
                        events.append(event)
                        state.hold_fired = True
                else:
                    if state.pending != gesture:
                        state.pending = gesture
                        state.pending_since = timestamp
                        state.pending_count = 1
                    else:
                        state.pending_count += 1
                    if state.pending_count >= self.config.minimum_consecutive_observations:
                        previous_gesture = state.current
                        candidate_since = state.pending_since
                        if previous_gesture is None:
                            event = self._event(state, TemporalGestureEventType.GESTURE_STARTED, timestamp,
                                                gesture=gesture, candidate_start_timestamp=candidate_since,
                                                confirmation_timestamp=timestamp,
                                                source_metadata=_metadata(candidates))
                        else:
                            event = self._event(state, TemporalGestureEventType.GESTURE_CHANGED, timestamp,
                                                previous_gesture=previous_gesture, new_gesture=gesture,
                                                candidate_start_timestamp=candidate_since,
                                                confirmation_timestamp=timestamp,
                                                source_metadata=_metadata(candidates))
                        frame_events.append(event)
                        events.append(event)
                        state.previous = previous_gesture
                        state.current = gesture
                        state.confirmed_at = timestamp
                        state.stable_since = candidate_since
                        state.pending = None
                        state.pending_since = None
                        state.pending_count = 0
                        state.hold_fired = False
                        state.hold_seconds = 0.0
                        state.source_metadata = _metadata(candidates)
            results.append(TemporalHandGestureResult(
                hand_id=candidates[0].hand_id, tracking_id=tracking_id, stream_id=active_stream,
                timestamp=timestamp,
                state=(TemporalGestureState.UNKNOWN if classification is None else
                       TemporalGestureState.NO_GESTURE if classification == "NO_GESTURE" else
                       TemporalGestureState.GESTURE),
                recognized_gesture=(HandGesture(classification) if classification not in {None, "NO_GESTURE"} else None),
                current_gesture=state.current, previous_confirmed_gesture=state.previous,
                pending_candidate=state.pending, consecutive_observations=state.pending_count,
                pending_start_timestamp=state.pending_since,
                minimum_consecutive_observations=self.config.minimum_consecutive_observations,
                stable=state.current is not None and state.pending is None,
                stable_start_timestamp=state.stable_since, confirmation_timestamp=state.confirmed_at,
                hold_duration_seconds=state.hold_seconds, hold_event_emitted=state.hold_fired,
                interruption_reason=interruption,
                source_gesture_results=tuple(candidates), events=tuple(frame_events),
            ))
            if state.current is None and state.pending is None:
                self._states.pop(key, None)
        return TemporalHandGestureFrameResult(results=tuple(results), events=tuple(events))

    def reset_stream(self, stream_id: str, *, timestamp: float | None = None,
                     reason: TemporalInterruptionReason = TemporalInterruptionReason.EXPLICIT_RESET
                     ) -> tuple[TemporalHandGestureEvent, ...]:
        events = []
        for key in sorted(key for key in self._states if key[0] == stream_id):
            state = self._states.pop(key)
            event = self._event(state, TemporalGestureEventType.GESTURE_INTERRUPTED,
                                state.last_timestamp if timestamp is None else timestamp,
                                gesture=state.current, reason_code=reason,
                                new_gesture=state.pending,
                                source_metadata=state.source_metadata)
            events.append(event)
        self._stream_timestamps.pop(stream_id, None)
        return tuple(events)

    def finish_stream(self, stream_id: str, *, timestamp: float | None = None
                      ) -> tuple[TemporalHandGestureEvent, ...]:
        return self.reset_stream(stream_id, timestamp=timestamp,
                                 reason=TemporalInterruptionReason.STREAM_ENDED)

    def finish(self) -> tuple[TemporalHandGestureEvent, ...]:
        events = []
        for stream_id in sorted(set(self._stream_timestamps) | {key[0] for key in self._states}):
            events.extend(self.finish_stream(stream_id))
        return tuple(events)

    @staticmethod
    def _event(state: _State, event_type: TemporalGestureEventType, timestamp: float, **kwargs):
        return TemporalHandGestureEvent(event_type=event_type, hand_id=state.hand_id,
                                        tracking_id=state.tracking_id, stream_id=state.stream_id,
                                        timestamp=timestamp, **kwargs)

    def _stateless(self, item: HandGestureRecognitionResult, timestamp: float,
                   reason: TemporalInterruptionReason, *, stream_id: str | None = None
                   ) -> TemporalHandGestureResult:
        return self._stateless_group([item], timestamp, reason, stream_id=stream_id)

    def _stateless_group(self, items: list[HandGestureRecognitionResult], timestamp: float,
                         reason: TemporalInterruptionReason, *, stream_id: str | None = None
                         ) -> TemporalHandGestureResult:
        item = items[0]
        return TemporalHandGestureResult(
            hand_id=item.hand_id, tracking_id=item.tracking_id, stream_id=stream_id or item.stream_id,
            timestamp=timestamp, state=TemporalGestureState.UNKNOWN, stable=False,
            recognized_gesture=None, current_gesture=None, previous_confirmed_gesture=None,
            pending_candidate=None, consecutive_observations=0,
            pending_start_timestamp=None,
            minimum_consecutive_observations=self.config.minimum_consecutive_observations,
            stable_start_timestamp=None, confirmation_timestamp=None, hold_duration_seconds=0.0,
            hold_event_emitted=False, interruption_reason=reason, source_gesture_results=tuple(items),
        )


def _classify(results: list[HandGestureRecognitionResult]) -> str | None:
    if len({item.hand_id for item in results}) != 1:
        return None
    if len({item.stream_id for item in results}) != 1 or len({item.tracking_id for item in results}) != 1:
        return None
    by_gesture = {item.gesture: item.status for item in results}
    if len(results) != len(HandGesture) or len(by_gesture) != len(HandGesture):
        return None
    if any(gesture not in by_gesture for gesture in HandGesture):
        return None
    matches = [gesture for gesture, status in by_gesture.items()
               if status == GestureRecognitionStatus.MATCH]
    unknown = any(status == GestureRecognitionStatus.UNKNOWN for status in by_gesture.values())
    if len(matches) > 1 or unknown:
        return None
    if len(matches) == 1:
        return matches[0].value
    return "NO_GESTURE"


def _metadata(results: list[HandGestureRecognitionResult]) -> tuple[Mapping[str, object], ...]:
    return tuple(item.model_dump(mode="json")["source_feature_metadata"] for item in results)


def _freeze(value):
    if isinstance(value, Mapping):
        from types import MappingProxyType
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value

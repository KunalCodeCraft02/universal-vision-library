"""Explicitly enabled detector orchestration and standardized scene assembly."""

from universal_vision.core.exceptions import ConfigurationError, PerceptionError, UnsupportedInstructionError
from universal_vision.core.registry import ComponentRegistry
from universal_vision.perception.base import PerceptionBackend
from universal_vision.perception.frames import Frame
from universal_vision.perception.identity import EntityIdManager, TrackingIdentityAssociator
from universal_vision.perception.models import Detection
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import Observation
from universal_vision.scene.scene_state import SceneState
from pydantic import BaseModel, ValidationError


class PerceptionManager:
    """Runs only enabled detectors; each active detector sees the same input frame."""

    def __init__(self, enabled: tuple[str, ...] = (), *, minimum_iou: float = 0.25,
                 hand_feature_recognizer=None, hand_feature_diagnostics: bool = False,
                 hand_gesture_recognizer=None, raised_hand_recognizer=None,
                 temporal_hand_gesture_recognizer=None, temporal_pose_action_recognizer=None) -> None:
        self._backends: ComponentRegistry[PerceptionBackend] = ComponentRegistry()
        self._enabled: list[str] = []
        self._initialized: set[str] = set()
        self._ids = EntityIdManager()
        self._tracking = TrackingIdentityAssociator(minimum_iou)
        self._initial_enabled = enabled
        self._last_timestamp: float | None = None
        self._hand_feature_recognizer = hand_feature_recognizer
        self._hand_feature_diagnostics = hand_feature_diagnostics
        self._hand_gesture_recognizer = hand_gesture_recognizer
        self._raised_hand_recognizer = raised_hand_recognizer
        self._temporal_hand_gesture_recognizer = temporal_hand_gesture_recognizer
        self._temporal_hand_gesture_events = ()
        self._temporal_hand_motion_recognizer = None
        self._temporal_hand_motion_events = ()
        self._temporal_pose_action_recognizer = temporal_pose_action_recognizer
        self._temporal_pose_action_events = ()

    @property
    def hand_feature_recognition_active(self) -> bool:
        return self._hand_feature_recognizer is not None

    @property
    def hand_feature_recognition_available(self) -> bool:
        return self.hand_feature_recognition_active and any(
            "hands.landmarks" in self.get_capabilities(name).features for name in self.names()
        )

    @property
    def hand_gesture_recognition_active(self) -> bool:
        return self._hand_gesture_recognizer is not None

    @property
    def hand_gesture_recognition_available(self) -> bool:
        return self.hand_gesture_recognition_active and self.hand_feature_recognition_available

    @property
    def temporal_hand_gesture_recognition_active(self) -> bool:
        return self._temporal_hand_gesture_recognizer is not None

    @property
    def temporal_hand_gesture_recognition_available(self) -> bool:
        return self.temporal_hand_gesture_recognition_active and self.hand_gesture_recognition_available

    @property
    def temporal_hand_gesture_events(self):
        return self._temporal_hand_gesture_events

    @property
    def temporal_hand_motion_recognition_active(self):
        return self._temporal_hand_motion_recognizer is not None

    @property
    def temporal_hand_motion_recognition_available(self):
        return self.temporal_hand_motion_recognition_active and any(
            "hands.landmarks" in self.get_capabilities(name).features for name in self.names())

    @property
    def temporal_hand_motion_events(self):
        return self._temporal_hand_motion_events

    def enable_temporal_hand_motion_recognition(self, config=None):
        from universal_vision.recognition.temporal_hand_motion import TemporalHandMotionRecognizer
        self._temporal_hand_motion_recognizer = TemporalHandMotionRecognizer(config)

    @property
    def raised_hand_recognition_active(self) -> bool:
        return self._raised_hand_recognizer is not None

    @property
    def raised_hand_recognition_available(self) -> bool:
        return self.raised_hand_recognition_active and any(
            "body.landmarks" in self.get_capabilities(name).features for name in self.names()
        )

    @property
    def temporal_pose_action_recognition_active(self):
        return self._temporal_pose_action_recognizer is not None

    @property
    def temporal_pose_action_events(self):
        return self._temporal_pose_action_events

    def enable_temporal_pose_action_recognition(self, config=None):
        from universal_vision.recognition.temporal_pose_actions import TemporalPoseActionRecognizer
        config = config or __import__("universal_vision.recognition.temporal_pose_actions", fromlist=["TemporalPoseActionConfig"]).TemporalPoseActionConfig()
        if not config.enabled:
            return
        self.enable_raised_hand_recognition()
        self._temporal_pose_action_recognizer = TemporalPoseActionRecognizer(config)

    def enable_hand_feature_recognition(self, config=None, *, diagnostics: bool = False) -> None:
        """Enable deterministic ``hands.finger_states`` processing explicitly."""
        from universal_vision.recognition.hand_features import HandFeatureRecognizer
        self._hand_feature_recognizer = HandFeatureRecognizer(config)
        self._hand_feature_diagnostics = diagnostics

    def enable_hand_gesture_recognition(self, config=None, *, diagnostics: bool = False) -> None:
        """Enable static gesture recognition on top of standardized finger states."""
        if self._hand_feature_recognizer is None:
            self.enable_hand_feature_recognition(config, diagnostics=diagnostics)
        from universal_vision.recognition.hand_gestures import HandGestureRecognizer
        self._hand_gesture_recognizer = HandGestureRecognizer()

    def enable_temporal_hand_gesture_recognition(self, config=None, *, diagnostics: bool = False,
                                                 feature_config=None) -> None:
        """Enable temporal processing over existing static gesture observations."""
        self.enable_hand_gesture_recognition(feature_config, diagnostics=diagnostics)
        from universal_vision.recognition.temporal_hand_gestures import TemporalHandGestureRecognizer
        self._temporal_hand_gesture_recognizer = TemporalHandGestureRecognizer(config)

    def enable_raised_hand_recognition(self, config=None) -> None:
        """Enable provider-independent raised-hand checks over pose landmarks."""
        from universal_vision.recognition.raised_hands import RaisedHandRecognizer
        self._raised_hand_recognizer = RaisedHandRecognizer(config)

    def register(self, backend: PerceptionBackend, *, replace: bool = False) -> None:
        self._backends.register(backend.name, backend, replace=replace)

    def register_factory(self, name: str, factory, *, provider: str,
                         capabilities, metadata: dict | None = None,
                         config_model: type[BaseModel] | None = None,
                         configuration: BaseModel | dict | None = None,
                         replace: bool = False) -> None:
        """Register a lazy backend using its declared capabilities.

        ``factory`` is called only when the backend is enabled. The registry never
        resolves import paths or evaluates configuration supplied as text.
        """
        if not provider or not provider.strip():
            raise ValueError("provider must be a non-empty name")
        if (config_model is None) != (configuration is None):
            raise ValueError("config_model and configuration must be provided together")
        try:
            validated_config = (configuration if isinstance(configuration, config_model)
                                else config_model.model_validate(configuration)) if config_model else None
        except (ValidationError, ValueError, TypeError) as exc:
            raise ConfigurationError(f"Invalid configuration for provider {provider!r}") from exc
        from universal_vision.perception.factory import LazyPerceptionBackend
        self._backends.register(name, LazyPerceptionBackend(name, provider, factory, capabilities,
                                                            metadata, validated_config),
                               replace=replace)

    def enable(self, name: str) -> None:
        backend = self._backends.get(name)
        if name in self._enabled:
            return
        try:
            backend.initialize()
        except Exception as exc:
            raise PerceptionError(f"Could not initialize detector {name!r}: {exc}") from exc
        self._initialized.add(name)
        self._enabled.append(name)

    def disable(self, name: str) -> None:
        backend = self._backends.get(name)
        if name not in self._enabled:
            return
        self._enabled.remove(name)
        self._initialized.discard(name)
        try:
            backend.close()
        except Exception as exc:
            raise PerceptionError(f"Could not close detector {name!r}: {exc}") from exc
        self._tracking.reset()

    def initialize(self) -> None:
        """Enable constructor-selected modules; no other backend is initialized."""
        for name in self._initial_enabled:
            self.enable(name)

    def get(self, name: str) -> PerceptionBackend:
        return self._backends.get(name)

    def unregister(self, name: str) -> PerceptionBackend:
        if name in self._enabled:
            self.disable(name)
        return self._backends.unregister(name)

    def names(self) -> tuple[str, ...]:
        return self._backends.names()

    @property
    def enabled_names(self) -> tuple[str, ...]:
        return tuple(self._enabled)

    def process_frame(self, frame: Frame) -> SceneState:
        if not self._enabled:
            raise ConfigurationError("Enable at least one detector before processing frames")
        if self._last_timestamp is not None and frame.timestamp <= self._last_timestamp:
            raise PerceptionError("Frame timestamps must increase strictly between process_frame calls")
        detections: list[Detection] = []
        for name in self._enabled:
            backend = self._backends.get(name)
            if name not in self._initialized:
                self.enable(name)
            try:
                batch = backend.process_frame(frame)
            except Exception as exc:
                raise PerceptionError(f"Detector {name!r} failed on frame {frame.frame_id!r}: {exc}") from exc
            detections.extend(batch.detections)

        values = tuple(detections)
        self._last_timestamp = frame.timestamp
        associated_indices = [index for index, detection in enumerate(values)
                              if detection.tracking_policy == "associate"]
        associated = self._tracking.assign(tuple(values[index] for index in associated_indices))
        track_ids: list[str | None] = [None] * len(values)
        for index, track_id in zip(associated_indices, associated):
            track_ids[index] = track_id
        for index, detection in enumerate(values):
            if detection.tracking_policy == "native":
                track_ids[index] = detection.tracking_id
        entities = []
        observations = []
        for detection, track_id in zip(values, track_ids):
            entity_id = self._ids.create(detection.source, frame.frame_id)
            entities.append(Entity(entity_id=entity_id, entity_type=detection.entity_type,
                                   tracking_id=track_id, label=detection.label))
            attrs = dict(detection.attributes)
            attrs["image_dimensions"] = (frame.width, frame.height)
            observations.append(Observation(entity_id=entity_id, timestamp=frame.timestamp,
                                            confidence=detection.confidence, source=detection.source,
                                            attributes=attrs, bounding_box=detection.bounding_box,
                                            landmarks=detection.landmarks,
                                            landmark_topology=detection.landmark_topology))
        if self._hand_feature_recognizer is not None:
            enriched = []
            for entity, observation in zip(entities, observations):
                if entity.entity_type.value != "hand":
                    enriched.append(observation)
                    continue
                result = self._hand_feature_recognizer.recognize(
                    entity, observation, image_size=(frame.width, frame.height),
                    include_diagnostics=self._hand_feature_diagnostics)
                attrs = dict(observation.attributes)
                attrs["finger_states"] = {finger.value: state.value
                                          for finger, state in result.finger_states.items()}
                attrs["finger_joint_angles_degrees"] = dict(result.joint_angles)
                attrs["finger_geometry_quality"] = dict(result.geometry_quality)
                attrs["finger_recognition"] = result.model_dump(mode="json", exclude_none=True)
                if self._hand_gesture_recognizer is not None:
                    from universal_vision.recognition.hand_gestures import HandGesture
                    gesture_results = tuple(
                        self._hand_gesture_recognizer.recognize(
                            result, gesture, stream_id=frame.stream_id)
                        for gesture in HandGesture
                    )
                    attrs["static_gestures"] = {
                        item.gesture.value: item.model_dump(mode="json") for item in gesture_results
                    }
                enriched.append(observation.model_copy(update={"attributes": attrs}))
            observations = enriched
        if self._temporal_hand_motion_recognizer is not None:
            temporal = self._temporal_hand_motion_recognizer.process_frame(
                frame.timestamp, tuple(zip(entities, observations)), stream_id=frame.stream_id)
            self._temporal_hand_motion_events = temporal.events
            by_entity = {item.entity_id: item for item in temporal.results}
            observations = [o.model_copy(update={"attributes": {**o.attributes,
                "temporal_hand_motion": by_entity[o.entity_id].model_dump(mode="json")}})
                if o.entity_id in by_entity else o for o in observations]
        if self._temporal_hand_gesture_recognizer is not None:
            from universal_vision.recognition.hand_gestures import HandGestureRecognitionResult
            source_results = []
            for observation in observations:
                serialized = observation.attributes.get("static_gestures")
                if isinstance(serialized, dict):
                    for value in serialized.values():
                        if isinstance(value, dict):
                            source_results.append(HandGestureRecognitionResult.model_validate(value))
            temporal_frame = self._temporal_hand_gesture_recognizer.process_frame(
                frame.timestamp, source_results, stream_id=frame.stream_id)
            self._temporal_hand_gesture_events = temporal_frame.events
            temporal_by_hand = {item.hand_id: item for item in temporal_frame.results}
            enriched = []
            for observation in observations:
                result = temporal_by_hand.get(observation.entity_id)
                if result is None:
                    enriched.append(observation)
                    continue
                attrs = dict(observation.attributes)
                attrs["temporal_gesture_recognition"] = result.model_dump(mode="json")
                enriched.append(observation.model_copy(update={"attributes": attrs}))
            observations = enriched
        if self._raised_hand_recognizer is not None:
            enriched = []
            for entity, observation in zip(entities, observations):
                if entity.entity_type not in {EntityType.BODY, EntityType.PERSON}:
                    enriched.append(observation)
                    continue
                result = self._raised_hand_recognizer.recognize(
                    entity, observation, stream_id=frame.stream_id)
                attrs = dict(observation.attributes)
                attrs["raised_hand_recognition"] = result.model_dump(mode="json")
                enriched.append(observation.model_copy(update={"attributes": attrs}))
            observations = enriched
        if self._temporal_pose_action_recognizer is not None:
            from universal_vision.recognition.raised_hands import RaisedHandRecognitionResult
            results = [RaisedHandRecognitionResult.model_validate(o.attributes["raised_hand_recognition"])
                       for o in observations if isinstance(o.attributes.get("raised_hand_recognition"), dict)]
            temporal = self._temporal_pose_action_recognizer.process_frame(
                frame.timestamp, results, stream_id=frame.stream_id)
            self._temporal_pose_action_events = temporal.events
            by_entity = {item.entity_id: item for item in temporal.results}
            observations = [o.model_copy(update={"attributes": {**o.attributes,
                "temporal_pose_actions": by_entity[o.entity_id].model_dump(mode="json")}})
                if o.entity_id in by_entity else o for o in observations]
        return SceneState(frame_id=frame.frame_id, timestamp=frame.timestamp,
                          entities=tuple(entities), observations=tuple(observations))

    def get_capabilities(self, name: str):
        return self._backends.get(name).get_capabilities()

    def configure_for_features(self, features: tuple[str, ...] | frozenset[str]) -> tuple[str, ...]:
        """Choose the smallest registered backend set covering features and enable it."""
        required = set(features)
        candidates = []
        for name in self.names():
            capabilities = self.get_capabilities(name)
            available = set(capabilities.features)
            if self.hand_feature_recognition_active and "hands.landmarks" in available:
                available.add("hands.finger_states")
                if self.hand_gesture_recognition_active:
                    available.add("hands.static_gestures")
            if self.raised_hand_recognition_active and "body.landmarks" in available:
                available.add("body.raised_hands")
            if self.temporal_hand_gesture_recognition_active and "hands.landmarks" in available:
                available.update({"hands.finger_states", "hands.static_gestures", "hands.temporal_gestures"})
            if self.temporal_hand_motion_recognition_active and "hands.landmarks" in available:
                available.add("hands.temporal_motion")
            useful = available & required
            if useful:
                candidates.append((name, useful))

        unavailable = required - set().union(*(provided for _, provided in candidates)) if candidates else required
        if unavailable:
            raise UnsupportedInstructionError(
                "No registered perception backend provides: " + ", ".join(sorted(unavailable))
            )

        # Exact branch-and-bound set cover: small adapter registries make this cheap,
        # and it avoids initializing a redundant detector when one backend covers more.
        best: tuple[str, ...] | None = None

        def search(remaining: set[str], chosen: tuple[str, ...]) -> None:
            nonlocal best
            if not remaining:
                if best is None or len(chosen) < len(best):
                    best = chosen
                return
            if best is not None and len(chosen) >= len(best):
                return
            eligible = [(name, provided) for name, provided in candidates
                        if name not in chosen and provided & remaining]
            pivot = min(remaining, key=lambda feature: sum(feature in provided for _, provided in eligible))
            options = [(name, provided) for name, provided in eligible if pivot in provided]
            options.sort(key=lambda item: (-len(item[1] & remaining), item[0] not in self._enabled, item[0]))
            for name, provided in options:
                search(remaining - provided, chosen + (name,))

        search(required, ())
        selected = list(best or ())

        # Keep explicitly selected engines minimal. Existing selected adapters stay loaded.
        for name in tuple(self._enabled):
            if name not in selected:
                self.disable(name)
        for name in selected:
            self.enable(name)
        return tuple(selected)

    def close(self) -> None:
        if self._temporal_hand_gesture_recognizer is not None:
            self._temporal_hand_gesture_events = self._temporal_hand_gesture_recognizer.finish()
        if self._temporal_hand_motion_recognizer is not None:
            self._temporal_hand_motion_events = self._temporal_hand_motion_recognizer.finish()
        pose_events = self._temporal_pose_action_recognizer.finish() if self._temporal_pose_action_recognizer else ()
        self._temporal_pose_action_events = pose_events
        errors = []
        for name in tuple(self._enabled):
            try:
                self._backends.get(name).close()
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        self._enabled.clear()
        self._initialized.clear()
        self._tracking.reset()
        self._last_timestamp = None
        if errors:
            raise PerceptionError("Errors while closing detectors: " + "; ".join(errors))

    def reset_stream(self, stream_id: str):
        """Reset stream-specific backend state when a caller ends a stream."""
        if not stream_id:
            raise ValueError("stream_id must not be empty")
        events = []
        if self._temporal_hand_gesture_recognizer is not None:
            self._temporal_hand_gesture_events = self._temporal_hand_gesture_recognizer.reset_stream(stream_id)
            events.extend(self._temporal_hand_gesture_events)
        if self._temporal_hand_motion_recognizer is not None:
            self._temporal_hand_motion_events = self._temporal_hand_motion_recognizer.reset_stream(stream_id)
            events.extend(self._temporal_hand_motion_events)
        if self._temporal_pose_action_recognizer is not None:
            self._temporal_pose_action_events = self._temporal_pose_action_recognizer.reset_stream(stream_id)
            events.extend(self._temporal_pose_action_events)
        for name in self._enabled:
            backend = self._backends.get(name)
            reset = getattr(backend, "reset_stream", None)
            if callable(reset):
                reset(stream_id)
        return tuple(events)

    def finish_temporal_recognition(self):
        events = []
        if self._temporal_hand_gesture_recognizer is not None:
            self._temporal_hand_gesture_events = self._temporal_hand_gesture_recognizer.finish()
            events.extend(self._temporal_hand_gesture_events)
        if self._temporal_hand_motion_recognizer is not None:
            self._temporal_hand_motion_events = self._temporal_hand_motion_recognizer.finish()
            events.extend(self._temporal_hand_motion_events)
        if self._temporal_pose_action_recognizer is not None:
            self._temporal_pose_action_events = self._temporal_pose_action_recognizer.finish()
            events.extend(self._temporal_pose_action_events)
        return tuple(events)

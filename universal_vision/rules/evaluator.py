"""Deterministic rule evaluation over normalized SceneState values only."""

from dataclasses import dataclass, field
import math
from typing import Callable

from universal_vision.rules.ast import (AllNode, AnyNode, ConditionNode, CooldownNode, FallingEdgeNode,
                                        HoldForNode, NotNode, PredicateNode, RisingEdgeNode, RuleAST,
                                        SequenceNode, WithinNode)
from universal_vision.rules.schema import RuleOperator
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import BoundingBox, Observation
from universal_vision.scene.scene_state import SceneState


@dataclass(frozen=True)
class RuleResult:
    rule_id: str
    timestamp: float
    matched: bool
    triggered: bool
    scope_id: str | None
    evidence_entity_ids: tuple[str, ...]
    debug: tuple[str, ...]


@dataclass
class _TemporalValue:
    started_at: float | None = None
    last_true_at: float | None = None
    last_timestamp: float | None = None
    previous: bool = False
    last_emitted_at: float | None = None
    sequence_index: int = 0
    sequence_started_at: float | None = None


PredicateHandler = Callable[[PredicateNode, SceneState, str | None, float], tuple[bool, tuple[str, ...]]]


class ConditionRegistry:
    """Explicit mapping from declarative operators to deterministic handlers."""

    def __init__(self) -> None:
        self._handlers: dict[RuleOperator, PredicateHandler] = {}

    def register(self, operator: RuleOperator, handler: PredicateHandler) -> None:
        if operator in self._handlers:
            raise ValueError(f"Condition {operator.value} is already registered")
        self._handlers[operator] = handler

    def get(self, operator: RuleOperator) -> PredicateHandler:
        try:
            return self._handlers[operator]
        except KeyError as exc:
            raise ValueError(f"No condition handler registered for {operator.value}") from exc


def _box_center(box: BoundingBox) -> tuple[float, float]:
    return ((box.x_min + box.x_max) / 2, (box.y_min + box.y_max) / 2)


class RuleEvaluator:
    """Stateful evaluator. State is isolated by rule, node path, and tracked subject."""

    def __init__(self, registry: ConditionRegistry | None = None, *,
                 max_gap_seconds: float | None = None) -> None:
        if max_gap_seconds is not None and (not isinstance(max_gap_seconds, (int, float))
                or isinstance(max_gap_seconds, bool) or not math.isfinite(max_gap_seconds)
                or max_gap_seconds <= 0):
            raise ValueError("max_gap_seconds must be a positive number or None")
        self.registry = registry or default_condition_registry()
        self.max_gap_seconds = float(max_gap_seconds) if max_gap_seconds is not None else None
        self._state: dict[tuple[str, str | None, str], _TemporalValue] = {}
        self._sequence_previous: dict[tuple[str, str | None, str, int], bool] = {}
        self._scope_timestamps: dict[tuple[str, str | None], float] = {}
        self._streams: dict[str, RuleEvaluator] = {}

    def reset(self, rule_id: str | None = None, scope_id: str | None = None, *,
              stream_id: str | None = None) -> None:
        """Reset temporal history, optionally limited to one stream/rule/scope.

        A named stream has independent state from the backward-compatible default
        stream. Calling reset without ``stream_id`` clears every stream.
        """
        if stream_id is not None:
            child = self._streams.get(stream_id)
            if child is not None:
                child.reset(rule_id, scope_id)
            if stream_id == "default":
                self._reset_local(rule_id, scope_id)
            return
        self._reset_local(rule_id, scope_id)
        for child in self._streams.values():
            child.reset(rule_id, scope_id)

    def _reset_local(self, rule_id: str | None, scope_id: str | None) -> None:
        if rule_id is None:
            self._state.clear()
            self._sequence_previous.clear()
            self._scope_timestamps.clear()
            return
        self._state = {key: value for key, value in self._state.items()
                       if not (key[0] == rule_id and (scope_id is None or key[1] == scope_id))}
        self._sequence_previous = {key: value for key, value in self._sequence_previous.items()
                                   if not (key[0] == rule_id and (scope_id is None or key[1] == scope_id))}
        self._scope_timestamps = {key: value for key, value in self._scope_timestamps.items()
                                  if not (key[0] == rule_id and (scope_id is None or key[1] == scope_id))}

    def evaluate(self, rule: RuleAST, scene: SceneState, *,
                 stream_id: str = "default") -> tuple[RuleResult, ...]:
        """Evaluate a standardized scene; temporal history is isolated by stream.

        ``max_gap_seconds`` (set on construction) resets a scope's temporal and
        edge history when adjacent evaluations are farther apart than that limit.
        ``None`` preserves the original unlimited-gap behavior.
        """
        if not isinstance(stream_id, str) or not stream_id:
            raise ValueError("stream_id must be a non-empty string")
        if stream_id != "default":
            child = self._streams.get(stream_id)
            if child is None:
                child = RuleEvaluator(self.registry, max_gap_seconds=self.max_gap_seconds)
                self._streams[stream_id] = child
            return child.evaluate(rule, scene)
        return self._evaluate_default_stream(rule, scene)

    def _evaluate_default_stream(self, rule: RuleAST, scene: SceneState) -> tuple[RuleResult, ...]:
        scopes: tuple[str | None, ...]
        if rule.subject_type is None:
            scopes = (None,)
        else:
            # Track IDs persist across frames. Entity IDs are a safe per-snapshot fallback.
            scopes = tuple(sorted({entity.tracking_id or entity.entity_id for entity in scene.entities
                                   if _entity_type_matches(entity.entity_type, rule.subject_type)}))
            if not scopes:
                scopes = ("__missing_subject__",)
        active_scopes = set(scopes)
        self._state = {key: value for key, value in self._state.items()
                       if key[0] != rule.rule_id or key[1] in active_scopes}
        self._sequence_previous = {key: value for key, value in self._sequence_previous.items()
                                   if key[0] != rule.rule_id or key[1] in active_scopes}
        self._scope_timestamps = {key: value for key, value in self._scope_timestamps.items()
                                  if key[0] != rule.rule_id or key[1] in active_scopes}
        results = []
        for scope in scopes:
            timestamp_key = (rule.rule_id, scope)
            previous_timestamp = self._scope_timestamps.get(timestamp_key)
            if previous_timestamp is not None and scene.timestamp <= previous_timestamp:
                raise ValueError(f"Rule {rule.rule_id!r} received non-monotonic timestamp {scene.timestamp}")
            if (previous_timestamp is not None and self.max_gap_seconds is not None
                    and scene.timestamp - previous_timestamp > self.max_gap_seconds):
                self._state = {key: value for key, value in self._state.items()
                               if not (key[0] == rule.rule_id and key[1] == scope)}
                self._sequence_previous = {key: value for key, value in self._sequence_previous.items()
                                           if not (key[0] == rule.rule_id and key[1] == scope)}
            self._scope_timestamps[timestamp_key] = scene.timestamp
            debug: list[str] = []
            matched, evidence = self._evaluate_node(rule, rule.condition, scene, scope, "root", debug)
            key = (rule.rule_id, scope, "$event")
            state = self._state.setdefault(key, _TemporalValue())
            triggered = matched and not state.previous
            state.previous = matched
            results.append(RuleResult(rule.rule_id, scene.timestamp, matched, triggered, scope,
                                      tuple(sorted(set(evidence))), tuple(debug)))
        return tuple(results)

    def _evaluate_node(self, rule: RuleAST, node: ConditionNode, scene: SceneState,
                       scope: str | None, path: str, debug: list[str]) -> tuple[bool, tuple[str, ...]]:
        state = self._state.setdefault((rule.rule_id, scope, path), _TemporalValue())
        timestamp = scene.timestamp
        if state.last_timestamp is not None and timestamp < state.last_timestamp:
            raise ValueError(f"Rule {rule.rule_id!r} received non-monotonic timestamp {timestamp}")
        state.last_timestamp = timestamp

        if isinstance(node, PredicateNode):
            handler = self.registry.get(node.operator)
            result = handler(node, scene, scope, max(rule.confidence_threshold, node.confidence_threshold))
            debug.append(f"{path}:{node.operator.value}={result[0]}")
            return result
        if isinstance(node, AllNode):
            values = [self._evaluate_node(rule, item, scene, scope, f"{path}/{i}", debug) for i, item in enumerate(node.children)]
            return all(value for value, _ in values), tuple(entity for _, ids in values for entity in ids)
        if isinstance(node, AnyNode):
            values = [self._evaluate_node(rule, item, scene, scope, f"{path}/{i}", debug) for i, item in enumerate(node.children)]
            return any(value for value, _ in values), tuple(entity for value, ids in values if value for entity in ids)
        if isinstance(node, NotNode):
            value, _ = self._evaluate_node(rule, node.child, scene, scope, f"{path}/not", debug)
            return not value, ()
        if isinstance(node, (HoldForNode, WithinNode, CooldownNode, RisingEdgeNode, FallingEdgeNode)):
            child, evidence = self._evaluate_node(rule, node.child, scene, scope, f"{path}/child", debug)
            previous = state.previous
            state.previous = child
            if isinstance(node, HoldForNode):
                if child:
                    state.started_at = timestamp if state.started_at is None else state.started_at
                    elapsed = min(timestamp - state.started_at, node.duration_seconds)
                    debug.append(f"{path}:duration={elapsed:.1f}/{node.duration_seconds:.1f}s")
                    return timestamp - state.started_at >= node.duration_seconds, evidence
                state.started_at = None
                debug.append(f"{path}:duration=0.0/{node.duration_seconds:.1f}s")
                return False, ()
            if isinstance(node, WithinNode):
                if child:
                    state.last_true_at = timestamp
                return state.last_true_at is not None and timestamp - state.last_true_at <= node.duration_seconds, evidence
            if isinstance(node, CooldownNode):
                rising = child and not previous
                allowed = state.last_emitted_at is None or timestamp - state.last_emitted_at >= node.duration_seconds
                if rising and allowed:
                    state.last_emitted_at = timestamp
                    return True, evidence
                return False, ()
            if isinstance(node, RisingEdgeNode):
                return child and not previous, evidence if child and not previous else ()
            return previous and not child, ()
        if isinstance(node, SequenceNode):
            if state.sequence_started_at is not None and timestamp - state.sequence_started_at > node.timeout_seconds:
                self._clear_sequence_history(rule.rule_id, scope, path)
                state.sequence_index = 0
                state.sequence_started_at = None
                debug.append(f"{path}:sequence_timeout_reset")
            if state.sequence_index >= len(node.steps):
                state.sequence_index = 0
                state.sequence_started_at = None
            step_node = node.steps[state.sequence_index]
            step_index = state.sequence_index
            matched, evidence = self._evaluate_node(rule, step_node, scene, scope,
                                                    f"{path}/step{step_index}", debug)
            edge_key = (rule.rule_id, scope, path, step_index)
            was_matched = self._sequence_previous.get(edge_key, False)
            self._sequence_previous[edge_key] = matched
            if matched and not was_matched:
                if state.sequence_index == 0:
                    state.sequence_started_at = timestamp
                state.sequence_index += 1
                if state.sequence_index == len(node.steps):
                    state.sequence_index = 0
                    state.sequence_started_at = None
                    self._clear_sequence_history(rule.rule_id, scope, path)
                    return True, evidence
                self._sequence_previous[(rule.rule_id, scope, path, state.sequence_index)] = False
            return False, ()
        raise TypeError(f"Unrecognized AST node type: {type(node).__name__}")

    def _clear_sequence_history(self, rule_id: str, scope: str | None, path: str) -> None:
        self._sequence_previous = {key: value for key, value in self._sequence_previous.items()
                                   if not (key[0] == rule_id and key[1] == scope and key[2] == path)}


def default_condition_registry() -> ConditionRegistry:
    registry = ConditionRegistry()
    for operator in RuleOperator:
        registry.register(operator, _predicate_handler)
    return registry


def _predicate_handler(node: PredicateNode, scene: SceneState, scope: str | None,
                       confidence_threshold: float) -> tuple[bool, tuple[str, ...]]:
    entities = {entity.entity_id: entity for entity in scene.entities}
    observations = [observation for observation in scene.observations
                    if observation.entity_id in entities and
                    ((observation.confidence is not None and observation.confidence >= confidence_threshold)
                     or (observation.confidence is None and confidence_threshold == 0.0))]
    selected: list[tuple[Entity, Observation]] = []
    for observation in observations:
        entity = entities[observation.entity_id]
        if node.entity_type is not None and not _entity_type_matches(entity.entity_type, node.entity_type):
            continue
        if node.entity_id is not None and entity.entity_id != node.entity_id:
            continue
        if node.tracking_id is not None and entity.tracking_id != node.tracking_id:
            continue
        if scope is not None and scope != "__missing_subject__":
            if not _belongs_to_scope(entity, scope, scene):
                continue
        selected.append((entity, observation))
    op = node.operator
    if op == RuleOperator.ENTITY_PRESENT:
        return bool(selected), tuple(item[0].entity_id for item in selected)
    if op == RuleOperator.TRACKED_ENTITY_PRESENT:
        tracked = [(entity, observation) for entity, observation in selected if entity.tracking_id is not None]
        return bool(tracked), tuple(item[0].entity_id for item in tracked)
    if op in {RuleOperator.COUNT_EQUALS, RuleOperator.COUNT_GREATER_THAN, RuleOperator.COUNT_LESS_THAN}:
        count = len({entity.entity_id for entity, _ in selected})
        okay = (count == node.value if op == RuleOperator.COUNT_EQUALS else
                count > node.value if op == RuleOperator.COUNT_GREATER_THAN else count < node.value)
        return okay, tuple(entity.entity_id for entity, _ in selected) if okay else ()
    if op == RuleOperator.RELATIONSHIP_IS:
        subject_ids = {entity.entity_id for entity, _ in selected}
        target_ids = {entity.entity_id for entity in scene.entities
                      if _entity_type_matches(entity.entity_type, node.other_entity_type)}
        matches = [relationship for relationship in scene.relationships
                   if relationship.subject_id in subject_ids and relationship.object_id in target_ids
                   and relationship.relationship_type.value == node.value
                   and relationship.confidence >= confidence_threshold]
        return bool(matches), tuple(sorted({relationship.subject_id for relationship in matches}))
    matched: list[str] = []
    for entity, observation in selected:
        attrs = observation.attributes
        if op not in {RuleOperator.GESTURE_IS, RuleOperator.POSE_IS, RuleOperator.MOVEMENT_IS,
                      RuleOperator.FINGER_STATE_IS, RuleOperator.RAISED_HAND_IS,
                      RuleOperator.POSE_ACTION,
                      RuleOperator.HAND_GESTURE_STABLE, RuleOperator.HAND_GESTURE_CHANGED,
                      RuleOperator.HAND_GESTURE_ENDED, RuleOperator.HAND_GESTURE_INTERRUPTED,
                      RuleOperator.HAND_MOTION_IS} and node.attribute and node.attribute not in attrs:
            continue
        actual = attrs.get(node.attribute) if node.attribute else None
        okay = False
        if op == RuleOperator.EQUALS:
            okay = actual == node.value
        elif op == RuleOperator.GREATER_THAN:
            okay = _number(actual) is not None and _number(node.value) is not None and actual > node.value
        elif op == RuleOperator.LESS_THAN:
            okay = _number(actual) is not None and _number(node.value) is not None and actual < node.value
        elif op in {RuleOperator.GESTURE_IS, RuleOperator.POSE_IS, RuleOperator.MOVEMENT_IS}:
            key = node.attribute or {RuleOperator.GESTURE_IS: "gesture", RuleOperator.POSE_IS: "pose",
                                     RuleOperator.MOVEMENT_IS: "movement"}[op]
            if op == RuleOperator.GESTURE_IS and entity.entity_type == EntityType.HAND:
                static_results = attrs.get("static_gestures")
                if isinstance(static_results, dict):
                    candidate = static_results.get(str(node.value))
                    okay = isinstance(candidate, dict) and candidate.get("status") == "MATCH"
                else:
                    # Keep compatibility with existing caller-supplied gesture attributes.
                    okay = attrs.get(key) == node.value
            else:
                okay = attrs.get(key) == node.value
        elif op == RuleOperator.FINGER_STATE_IS:
            states = attrs.get("finger_states")
            okay = isinstance(states, dict) and states.get(node.attribute) == node.value
        elif op == RuleOperator.RAISED_HAND_IS:
            result = attrs.get("raised_hand_recognition")
            condition_results = result.get("condition_results") if isinstance(result, dict) else None
            okay = (isinstance(condition_results, list) and any(
                isinstance(item, dict) and item.get("classification") == node.value
                and item.get("status") == "MATCH" for item in condition_results))
        elif op == RuleOperator.POSE_ACTION:
            temporal = attrs.get("temporal_pose_actions")
            events = temporal.get("events") if isinstance(temporal, dict) else None
            okay = isinstance(events, list) and any(
                isinstance(event, dict) and event.get("event_type") == node.value
                and (node.attribute is None or event.get("side") == node.attribute)
                for event in events)
        elif op == RuleOperator.HAND_GESTURE_STABLE:
            temporal = attrs.get("temporal_gesture_recognition")
            okay = (isinstance(temporal, dict) and temporal.get("stable") is True
                    and temporal.get("current_gesture") == node.value)
        elif op in {RuleOperator.HAND_GESTURE_CHANGED, RuleOperator.HAND_GESTURE_ENDED,
                    RuleOperator.HAND_GESTURE_INTERRUPTED}:
            temporal = attrs.get("temporal_gesture_recognition")
            events = temporal.get("events") if isinstance(temporal, dict) else None
            if isinstance(events, list):
                if op == RuleOperator.HAND_GESTURE_CHANGED:
                    previous, new = node.value.split("->")
                    okay = any(isinstance(event, dict) and event.get("event_type") == "GESTURE_CHANGED"
                               and event.get("previous_gesture") == previous
                               and event.get("new_gesture") == new for event in events)
                elif op == RuleOperator.HAND_GESTURE_ENDED:
                    okay = any(isinstance(event, dict) and event.get("event_type") == "GESTURE_ENDED"
                               and event.get("gesture") == node.value for event in events)
                else:
                    okay = any(isinstance(event, dict) and event.get("event_type") == "GESTURE_INTERRUPTED"
                               and (node.value == "ANY" or event.get("reason_code") == node.value)
                               for event in events)
        elif op == RuleOperator.HAND_MOTION_IS:
            motion = attrs.get("temporal_hand_motion")
            events = motion.get("events") if isinstance(motion, dict) else None
            okay = isinstance(events, list) and any(
                isinstance(event, dict) and event.get("event_type") == "WAVING_STARTED"
                and (node.attribute is None or event.get("handedness") == node.attribute)
                for event in events)
        elif op == RuleOperator.ANGLE_BETWEEN:
            angle = _number(attrs.get(node.attribute)) if node.attribute else None
            okay = angle is not None and node.minimum <= angle <= node.maximum
        elif op in {RuleOperator.POSITION_INSIDE, RuleOperator.POSITION_OUTSIDE}:
            box = observation.bounding_box
            center = ((box.x_min + box.x_max) / 2, (box.y_min + box.y_max) / 2) if box else None
            inside = center is not None and node.region[0] <= center[0] <= node.region[2] and node.region[1] <= center[1] <= node.region[3]
            okay = inside if op == RuleOperator.POSITION_INSIDE else center is not None and not inside
        elif op in {RuleOperator.DISTANCE_BELOW, RuleOperator.DISTANCE_ABOVE}:
            if observation.bounding_box:
                x, y = _box_center(observation.bounding_box)
                other_entities = {e.entity_id: e for e in scene.entities
                                 if _entity_type_matches(e.entity_type, node.other_entity_type)}
                others = [o for o in scene.observations if o.entity_id in other_entities and o.bounding_box
                          and ((o.confidence is not None and o.confidence >= confidence_threshold)
                               or (o.confidence is None and confidence_threshold == 0.0))
                          and o.entity_id != entity.entity_id]
                distances = [((x - _box_center(o.bounding_box)[0]) ** 2 + (y - _box_center(o.bounding_box)[1]) ** 2) ** 0.5 for o in others]
                threshold = node.minimum
                if distances and threshold is not None:
                    distance = min(distances)
                    okay = distance < threshold if op == RuleOperator.DISTANCE_BELOW else distance > threshold
        if okay:
            matched.append(entity.entity_id)
    return bool(matched), tuple(matched)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return float(value)


def _belongs_to_scope(entity: Entity, scope: str, scene: SceneState) -> bool:
    if entity.tracking_id == scope or entity.entity_id == scope:
        return True
    scope_entities = {item.entity_id for item in scene.entities
                      if item.entity_id == scope or item.tracking_id == scope}
    if not scope_entities:
        return False
    return any(
        (relationship.subject_id in scope_entities and relationship.object_id == entity.entity_id)
        or (relationship.object_id in scope_entities and relationship.subject_id == entity.entity_id)
        for relationship in scene.relationships
        if relationship.relationship_type.value == "part_of"
    )


def _entity_type_matches(actual: EntityType, requested: EntityType | None) -> bool:
    # Pose Landmarker reports a tracked BODY; natural-language rules commonly call
    # that same whole-person observation a PERSON.
    return actual == requested or (requested == EntityType.PERSON and actual == EntityType.BODY)

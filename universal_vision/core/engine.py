"""Composition root for the complete local instruction-to-event pipeline."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import logging
import math
import queue
import threading
import time
from collections import deque
from uuid import uuid4

from universal_vision.ai.base import LocalJSONProvider
from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.models import CompilationResult
from universal_vision.ai.parser import InstructionParser
from universal_vision.ai.provider import LocalLLMProvider
from universal_vision.ai.semantic import inspect_rule
from universal_vision.core.exceptions import (EngineError, InstructionClarificationError,
                                              UnsupportedInstructionError)
from universal_vision.events.dispatcher import EventDispatcher
from universal_vision.events.models import VisionEvent
from universal_vision.events.registry import EventCallback, EventRegistry
from universal_vision.debug import DebugSnapshot, DebugVisualizer, rule_debug_lines
from universal_vision.perception.frames import Frame, FrameSource
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.sources import OpenCVCameraSource
from universal_vision.rules.ast import RuleAST
from universal_vision.rules.compiler import compile_rule
from universal_vision.rules.evaluator import RuleEvaluator
from universal_vision.rules.schema import RuleDefinition
from universal_vision.scene.scene_state import SceneState

logger = logging.getLogger("universal_vision.engine")


@dataclass(frozen=True)
class CompiledInstruction:
    instruction: str
    ast: RuleAST
    required_features: tuple[str, ...]


class VisionEngine:
    """Compile instructions, select detectors, evaluate scenes, and dispatch events.

    All frame work is sequential on the caller's thread. Registered callbacks run on
    one bounded background queue so slow user callbacks do not block camera inference.
    """

    def __init__(self, instructions: str | Iterable[str] = (), *,
                 perception_manager: PerceptionManager | None = None,
                 parser: InstructionParser | None = None,
                 provider: LocalJSONProvider | None = None,
                 frame_source: FrameSource | None = None,
                 processing_hz: float | None = None,
                 callback_queue_size: int = 64,
                 max_consecutive_errors: int = 5,
                 on_error: Callable[[Exception], None] | None = None,
                 debug_callback: Callable[[object, DebugSnapshot], None] | None = None,
                 debug_event_history: int = 20) -> None:
        if processing_hz is not None and (not math.isfinite(processing_hz) or processing_hz <= 0):
            raise ValueError("processing_hz must be positive or None")
        if callback_queue_size < 1 or max_consecutive_errors < 1:
            raise ValueError("callback_queue_size and max_consecutive_errors must be positive")
        self.perception_manager = perception_manager or PerceptionManager()
        self.frame_source = frame_source
        self.processing_hz = processing_hz
        self.max_consecutive_errors = max_consecutive_errors
        self.on_error = on_error
        self.debug_callback = debug_callback
        self.debug_visualizer = DebugVisualizer(debug_event_history)
        self._debug_queue: queue.Queue[tuple[Frame, DebugSnapshot] | None] = queue.Queue(maxsize=1)
        self._debug_thread: threading.Thread | None = None
        self._debug_fps = 0.0
        self._debug_last_time: float | None = None
        self._debug_latency_ms: float | None = None
        self._debug_rule_lines: tuple[str, ...] = ()
        self._latest_scene: SceneState | None = None
        self.events = EventRegistry()
        self._dispatcher = EventDispatcher(self.events)
        self._callback_queue: queue.Queue[VisionEvent | None] = queue.Queue(maxsize=callback_queue_size)
        self._callback_thread: threading.Thread | None = None
        self._callback_errors: list[str] = []
        self._dropped_events = 0
        self._closed = False
        self._stop_event = threading.Event()
        self._prepared = False
        self._source_initialized = False
        self._last_timestamp: float | None = None
        self._rules: list[CompiledInstruction] = []
        self._rule_ids: set[str] = set()
        self._evaluator = RuleEvaluator()

        if parser is not None:
            self.parser = parser
        else:
            capabilities = CapabilityRegistry.from_perception_manager(self.perception_manager, enabled_only=False)
            self.parser = InstructionParser(provider or LocalLLMProvider(), capabilities)

        if isinstance(instructions, str):
            instructions = (instructions,) if instructions.strip() else ()
        for instruction in instructions:
            self.add_instruction(instruction)

    @property
    def compiled_instructions(self) -> tuple[CompiledInstruction, ...]:
        return tuple(self._rules)

    @property
    def callback_errors(self) -> tuple[str, ...]:
        return tuple(self._callback_errors)

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    def add_instruction(self, instruction: str) -> CompilationResult:
        self._ensure_open()
        result = self.parser.parse(instruction)
        if result.disposition != "ready" or not result.compiled or not isinstance(result.ast, RuleAST):
            reason = result.explanation or result.clarification_question or result.disposition
            if result.disposition == "clarification":
                raise InstructionClarificationError(result.clarification_question or "Please clarify the instruction")
            if result.disposition == "unsupported":
                raise UnsupportedInstructionError(reason)
            raise EngineError(f"Instruction did not compile ({result.disposition}): {reason}")
        if result.rule_id in self._rule_ids:
            raise EngineError(f"Rule ID {result.rule_id!r} is already registered")
        compiled = CompiledInstruction(instruction, result.ast, result.requested_features)
        self._rules.append(compiled)
        self._rule_ids.add(result.rule_id)
        self._prepared = False
        return result

    def register_callback(self, name: str, callback: EventCallback, *, replace: bool = False) -> None:
        self._ensure_open()
        self.events.register(name, callback, replace=replace)

    def add_rule(self, definition: RuleDefinition | dict) -> RuleAST:
        """Add an explicit declarative rule without invoking the language model."""
        self._ensure_open()
        validated = definition if isinstance(definition, RuleDefinition) else RuleDefinition.model_validate(definition)
        ast = compile_rule(validated)
        if ast.rule_id in self._rule_ids:
            raise EngineError(f"Rule ID {ast.rule_id!r} is already registered")
        report = inspect_rule(validated.condition, validated.subject_type)
        missing = sorted(feature for feature in report.required_features if not self.parser.capabilities.has(feature))
        if missing:
            raise UnsupportedInstructionError("No configured capability for: " + ", ".join(missing))
        self._rules.append(CompiledInstruction("explicit_rule", ast, tuple(sorted(report.required_features))))
        self._rule_ids.add(ast.rule_id)
        self._prepared = False
        return ast

    def prepare(self) -> tuple[str, ...]:
        self._ensure_open()
        if self._prepared:
            return self.perception_manager.enabled_names
        if not self._rules:
            raise EngineError("Add at least one natural-language instruction before running the engine")
        features = tuple(sorted({feature for rule in self._rules for feature in rule.required_features}))
        selected = self.perception_manager.configure_for_features(features)
        if self.frame_source is not None and not self._source_initialized:
            self.frame_source.initialize()
            self._source_initialized = True
        self._prepared = True
        return selected

    def process(self, frame: Frame) -> tuple[SceneState, tuple[VisionEvent, ...]]:
        """Process one current frame; callers can also drive a camera loop themselves."""
        self._ensure_open()
        if not self._prepared:
            self.prepare()
        if self._last_timestamp is not None and frame.timestamp <= self._last_timestamp:
            raise EngineError("Frame timestamps must increase strictly; stale frames are rejected")
        self._last_timestamp = frame.timestamp
        started = time.perf_counter()
        scene = self.perception_manager.process_frame(frame)
        self._latest_scene = scene
        emitted: list[VisionEvent] = []
        debug_lines: list[str] = []
        for rule in self._rules:
            results = self._evaluator.evaluate(rule.ast, scene)
            debug_lines.extend(rule_debug_lines(rule.ast.rule_id, results))
            for result in results:
                if not result.triggered:
                    continue
                event = VisionEvent(event_id=str(uuid4()), name=rule.ast.event_name,
                                    timestamp=scene.timestamp,
                                    entity_ids=result.evidence_entity_ids,
                                    data={"rule_id": result.rule_id, "scope_id": result.scope_id,
                                          "debug": result.debug})
                emitted.append(event)
                self.debug_visualizer.events.append(f"{event.name} at {event.timestamp:.3f}")
                self._enqueue_event(event)
        for event in self.perception_manager.temporal_hand_gesture_events:
            public_event = self._temporal_vision_event(event)
            emitted.append(public_event)
            self._enqueue_event(public_event)
        for event in self.perception_manager.temporal_hand_motion_events:
            public_event = self._temporal_vision_event(event)
            emitted.append(public_event)
            self._enqueue_event(public_event)
        for event in self.perception_manager.temporal_pose_action_events:
            public_event = self._temporal_vision_event(event)
            emitted.append(public_event)
            self._enqueue_event(public_event)
        self._debug_latency_ms = (time.perf_counter() - started) * 1000
        now = time.perf_counter()
        if self._debug_last_time is not None and now > self._debug_last_time:
            sample = 1.0 / (now - self._debug_last_time)
            self._debug_fps = sample if not self._debug_fps else .2 * sample + .8 * self._debug_fps
        self._debug_last_time = now
        self._debug_rule_lines = tuple(debug_lines)
        if self.debug_callback is not None:
            snapshot = DebugSnapshot(self.frame_source is not None or frame.source != "unknown", self._detector_debug_status(), scene, self._debug_rule_lines,
                tuple(self.debug_visualizer.events), self._debug_fps, self._debug_latency_ms)
            try:
                self._debug_queue.put_nowait((frame, snapshot))
            except queue.Full:
                try:
                    self._debug_queue.get_nowait()
                    self._debug_queue.task_done()
                except queue.Empty:
                    pass
                try:
                    self._debug_queue.put_nowait((frame, snapshot))
                except queue.Full:
                    pass
            self._start_debug_worker()
        return scene, tuple(emitted)

    @property
    def debug_output(self) -> str:
        """Latest textual diagnostics; empty until at least one frame is processed."""
        if self._last_timestamp is None:
            return ""
        if self._latest_scene is None:
            return ""
        snapshot = DebugSnapshot(self.frame_source is not None, self._detector_debug_status(),
            # The latest scene is retained by the worker snapshot when visualization is enabled.
            self._latest_scene, self._debug_rule_lines, tuple(self.debug_visualizer.events),
            self._debug_fps, self._debug_latency_ms)
        return snapshot.format()

    def _detector_debug_status(self) -> tuple[tuple[str, bool], ...]:
        result = []
        type_terms = {"face": "face", "hand": "hand", "body": "body", "object": "object"}
        for display, term in type_terms.items():
            active = False
            for backend_name in self.perception_manager.enabled_names:
                try:
                    caps = self.perception_manager.get_capabilities(backend_name)
                    active |= any(entity.value == term for entity in caps.entity_types)
                except Exception:
                    active |= term in backend_name.lower()
            result.append((display, active))
        return tuple(result)

    def run(self, *, max_frames: int | None = None,
            on_frame: Callable[[Frame, SceneState], None] | None = None) -> int:
        """Acquire/process frames until source EOF, frame limit, or explicit shutdown.

        Transient source/inference errors are reported and skipped. Repeated failures
        stop with an explicit EngineError after ``max_consecutive_errors``.
        """
        if self.frame_source is None:
            raise EngineError("run() requires a frame_source; use process(frame) otherwise")
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive or None")
        self.prepare()
        self._start_callback_worker()
        processed = 0
        consecutive_errors = 0
        interval = 1.0 / self.processing_hz if self.processing_hz else 0.0
        next_allowed = time.monotonic()
        while not self._closed and not self._stop_event.is_set() and (max_frames is None or processed < max_frames):
            try:
                frame = self.frame_source.read()
                if frame is None:
                    break
                now = time.monotonic()
                if now < next_allowed:
                    # Read and discard over-rate frames to avoid stale camera buffers.
                    time.sleep(min(next_allowed - now, interval / 4))
                    continue
                scene, _ = self.process(frame)
                if on_frame is not None:
                    on_frame(frame, scene)
                processed += 1
                consecutive_errors = 0
                next_allowed = time.monotonic() + interval
            except Exception as exc:
                consecutive_errors += 1
                self._report_error(exc)
                if consecutive_errors >= self.max_consecutive_errors:
                    raise EngineError(
                        f"Stopping after {consecutive_errors} consecutive source/pipeline failures: {exc}"
                    ) from exc
                if interval:
                    time.sleep(min(interval, 0.1))
        return processed

    def request_stop(self) -> None:
        """Ask an active run loop to finish after its current frame."""
        self._stop_event.set()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors = []
        if self.frame_source is not None:
            try:
                self.frame_source.close()
            except Exception as exc:
                errors.append(f"frame source close failed: {exc}")
        for event in self.perception_manager.finish_temporal_recognition():
            self._enqueue_event(self._temporal_vision_event(event))
        try:
            self.perception_manager.close()
        except Exception as exc:
            errors.append(f"perception close failed: {exc}")
        thread = self._callback_thread
        if thread is not None and thread.is_alive():
            try:
                self._callback_queue.put(None, timeout=5.0)
            except queue.Full:
                errors.append("callback worker queue remained full during shutdown")
            thread.join(timeout=5.0)
            if thread.is_alive():
                errors.append("callback worker did not stop within 5 seconds")
        if self._debug_thread is not None and self._debug_thread.is_alive():
            try:
                self._debug_queue.put_nowait(None)
            except queue.Full:
                try:
                    self._debug_queue.get_nowait()
                    self._debug_queue.task_done()
                    self._debug_queue.put_nowait(None)
                except queue.Empty:
                    pass
            self._debug_thread.join(timeout=5.0)
            if self._debug_thread.is_alive():
                errors.append("debug visualization worker did not stop within 5 seconds")
        if errors:
            raise EngineError("; ".join(errors))

    def __enter__(self) -> "VisionEngine":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _enqueue_event(self, event: VisionEvent) -> None:
        if not self.events.names():
            return
        self._start_callback_worker()
        try:
            self._callback_queue.put_nowait(event)
        except queue.Full:
            self._dropped_events += 1
            self._report_error(EngineError("Callback event queue is full; event delivery was dropped"))

    def dispatch_temporal_events(self, events) -> tuple[VisionEvent, ...]:
        """Route lifecycle-generated temporal events through registered callbacks."""
        output = tuple(self._temporal_vision_event(event) for event in events)
        for event in output:
            self._enqueue_event(event)
        return output

    @staticmethod
    def _temporal_vision_event(event) -> VisionEvent:
        return VisionEvent(event_id=str(uuid4()), name=event.event_type.value,
                           timestamp=event.timestamp, entity_ids=(getattr(event, "hand_id", None) or event.entity_id,),
                           data=event.model_dump(mode="json"))

    def _start_callback_worker(self) -> None:
        if self._callback_thread is None:
            self._callback_thread = threading.Thread(target=self._dispatch_loop,
                                                    name="universal-vision-events", daemon=True)
            self._callback_thread.start()

    def _start_debug_worker(self) -> None:
        if self._debug_thread is None:
            self._debug_thread = threading.Thread(target=self._debug_loop,
                name="universal-vision-debug", daemon=True)
            self._debug_thread.start()

    def _debug_loop(self) -> None:
        while True:
            item = self._debug_queue.get()
            try:
                if item is None:
                    return
                frame, snapshot = item
                try:
                    rendered = self.debug_visualizer.render(frame, snapshot)
                    self.debug_callback(rendered, snapshot)
                except Exception as exc:
                    logger.warning("Debug visualization failed: %s", exc)
            finally:
                self._debug_queue.task_done()

    def _dispatch_loop(self) -> None:
        while True:
            event = self._callback_queue.get()
            try:
                if event is None:
                    return
                report = self._dispatcher.dispatch(self.events.names(), event)
                if report.errors:
                    self._callback_errors.extend(report.errors)
                    for error in report.errors:
                        logger.error("Event callback failed: %s", error)
            finally:
                self._callback_queue.task_done()

    def _report_error(self, error: Exception) -> None:
        logger.error("Vision pipeline error: %s", error,
                     exc_info=(type(error), error, error.__traceback__))
        if self.on_error is not None:
            try:
                self.on_error(error)
            except Exception:
                logger.exception("Vision engine error handler failed")

    def _ensure_open(self) -> None:
        if self._closed:
            raise EngineError("VisionEngine is closed")


def camera_engine(instructions: str | Iterable[str], *, camera_index: int = 0,
                  processing_hz: float | None = None, **kwargs) -> VisionEngine:
    """Convenience constructor for a local webcam source."""
    return VisionEngine(instructions, frame_source=OpenCVCameraSource(camera_index),
                        processing_hz=processing_hz, **kwargs)

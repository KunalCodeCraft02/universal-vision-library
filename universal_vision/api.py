"""Intuitive public session API built on the lower-level deterministic pipeline."""

from collections.abc import Callable
import logging
from pathlib import Path
import threading
import time

from pydantic import ValidationError

from universal_vision.ai.base import LocalJSONProvider
from universal_vision.ai.parser import InstructionParser
from universal_vision.ai.provider import LocalLLMProvider, LocalModelConfig
from universal_vision.config import InputKind, VisionConfig
from universal_vision.core.engine import VisionEngine
from universal_vision.debug import PreviewOptions, fit_preview_canvas, render_scene_overlay
from universal_vision.core.exceptions import (EngineError, InstructionClarificationError, PerceptionError,
                                              UnsupportedInstructionError)
from universal_vision.events.models import VisionEvent
from universal_vision.events.registry import EventCallback
from universal_vision.errors import (CameraUnavailableError, ClarificationRequiredError, InvalidCallbackError,
                                     InvalidConfigurationError, InvalidInstructionError,
                                     LocalLLMUnavailableError, MissingDetectorError,
                                     ModelUnavailableError, PreviewUnavailableError,
                                     UnsupportedDetectionError, VisionError)
from universal_vision.perception.manager import PerceptionManager
from universal_vision.perception.models import DetectorCapabilities
from universal_vision.perception.sources import ImageSource, OpenCVCameraSource, VideoFileSource
from universal_vision.rules.schema import RuleDefinition
from universal_vision.scene.scene_state import SceneState
from universal_vision.scene.entities import EntityType
from universal_vision.utils.logging import configure_logging

logger = logging.getLogger("universal_vision.api")

Camera = OpenCVCameraSource
Video = VideoFileSource
Image = ImageSource


class Vision:
    """Developer session exposing events, lifecycle, preview, and configuration."""

    def __init__(self, config: VisionConfig, engine: VisionEngine, *, source: object,
                 built_in_manager: bool) -> None:
        self.config = config
        self._engine = engine
        self._source = source
        self._built_in_manager = built_in_manager
        self._handlers: dict[str, list[EventCallback]] = {}
        self._handler_lock = threading.RLock()
        self._router_registered = False
        self._running = False
        self._closed = False
        self._lifecycle_lock = threading.Lock()

    def on(self, event_name: str, callback: EventCallback | None = None):
        """Register one or more handlers; supports ``@vision.on(name)``."""
        if not isinstance(event_name, str) or not event_name.strip():
            raise InvalidCallbackError("Event name must be a non-empty string")
        if callback is None:
            def decorator(function):
                self.on(event_name, function)
                return function
            return decorator
        if not callable(callback):
            raise InvalidCallbackError("Event callback must be callable")
        if self._closed:
            raise InvalidCallbackError("Callbacks cannot be registered after the vision session is closed")
        with self._handler_lock:
            handlers = self._handlers.setdefault(event_name, [])
            if callback not in handlers:
                handlers.append(callback)
            if not self._router_registered:
                self._engine.register_callback("__public_event_router__", self._route_event)
                self._router_registered = True
        return callback

    def off(self, event_name: str, callback: EventCallback | None = None) -> bool:
        """Remove one handler, or all handlers for an event; return whether changed."""
        if not isinstance(event_name, str) or not event_name.strip():
            raise InvalidCallbackError("Event name must be a non-empty string")
        if callback is not None and not callable(callback):
            raise InvalidCallbackError("Event callback must be callable")
        with self._handler_lock:
            handlers = self._handlers.get(event_name)
            if not handlers:
                return False
            if callback is None:
                del self._handlers[event_name]
                return True
            try:
                handlers.remove(callback)
            except ValueError:
                return False
            if not handlers:
                del self._handlers[event_name]
            return True

    def explain(self) -> str:
        """Describe compiled intent and feature requirements without exposing AST internals."""
        lines = [f"Universal Vision: {len(self._engine.compiled_instructions)} rule(s)"]
        for item in self._engine.compiled_instructions:
            lines.append(f"- Rule {item.ast.rule_id!r}")
            if item.instruction != "explicit_rule":
                lines.append(f"  Instruction: {item.instruction.strip()}")
            lines.append("  Required detection: " + (", ".join(item.required_features) or "none"))
            lines.append(f"  Event: {item.ast.event_name}")
        if self.config.debug:
            lines.append("Debug mode: enabled")
        return "\n".join(lines)

    def preview(self, *, max_frames: int | None = None, window_name: str = "Universal Vision",
                show_boxes: bool = True, show_landmarks: bool = True,
                show_connections: bool = True, show_labels: bool = True,
                show_tracking_ids: bool = True, show_confidence: bool = True,
                show_fps: bool = True, show_frame_number: bool = True,
                show_face_mesh: bool = False, max_width: int = 1280,
                max_height: int = 720,
                show_hand_features: bool = False,
                hand_panel_width: int = 380,
                on_scene: Callable[[SceneState], None] | None = None) -> int:
        """Run inference on original frames and display a fitted, topology-aware overlay."""
        try:
            import cv2
        except ImportError as exc:
            raise PreviewUnavailableError("Preview requires the optional OpenCV package") from exc

        try:
            options = PreviewOptions(show_boxes=show_boxes, show_landmarks=show_landmarks,
                                     show_connections=show_connections, show_labels=show_labels,
                                     show_tracking_ids=show_tracking_ids, show_confidence=show_confidence,
                                     show_fps=show_fps, show_frame_number=show_frame_number,
                                     show_face_mesh=show_face_mesh, max_width=max_width,
                                     max_height=max_height, show_hand_features=show_hand_features,
                                     hand_panel_width=hand_panel_width)
        except ValueError as exc:
            raise InvalidConfigurationError("Preview display options are invalid") from exc
        frame_number = 0
        previous_frame_time: float | None = None
        display_fps = 0.0
        display_errors: list[Exception] = []

        def show(frame, scene: SceneState) -> None:
            nonlocal frame_number, previous_frame_time, display_fps
            now = time.perf_counter()
            if previous_frame_time is not None and now > previous_frame_time:
                sample = 1.0 / (now - previous_frame_time)
                display_fps = sample if not display_fps else .2 * sample + .8 * display_fps
            previous_frame_time = now
            frame_number += 1
            if on_scene is not None:
                try:
                    on_scene(scene)
                except Exception as exc:
                    logger.warning("Preview scene callback failed (%s)", type(exc).__name__)
            try:
                canvas = render_scene_overlay(frame, scene, options=options, fps=display_fps,
                                              frame_number=frame_number)
            except Exception as exc:
                # Overlay failures are isolated from the already evaluated scene.
                logger.warning("Preview overlay failed (%s); displaying the source frame", type(exc).__name__)
                try:
                    source_image = frame.image.copy()
                    if getattr(source_image, "ndim", 0) == 3 and frame.color_space == "RGB":
                        source_image = cv2.cvtColor(source_image, cv2.COLOR_RGB2BGR)
                    canvas = fit_preview_canvas(source_image, options.max_width, options.max_height)
                except Exception:
                    canvas = frame.image.copy()
            try:
                cv2.imshow(window_name, canvas)
            except Exception as exc:
                logger.warning("Preview display failed (%s); stopping preview", type(exc).__name__)
                display_errors.append(exc)
                self._engine.request_stop()
                return
            wait = 0 if isinstance(self._source, ImageSource) else 1
            try:
                if cv2.waitKey(wait) & 0xFF == ord("q"):
                    self._engine.request_stop()
            except Exception as exc:
                logger.warning("Preview input failed (%s); stopping preview", type(exc).__name__)
                display_errors.append(exc)
                self._engine.request_stop()

        try:
            processed = self._execute(max_frames=max_frames, on_frame=show)
            if display_errors:
                raise PreviewUnavailableError("Could not display or control the preview window") from display_errors[0]
            return processed
        except Exception as exc:
            if isinstance(exc, VisionError):
                raise
            raise PreviewUnavailableError("Could not display the preview window") from exc
        finally:
            try:
                cv2.destroyWindow(window_name)
            except Exception:
                pass

    def start(self, *, max_frames: int | None = None) -> int:
        """Start the configured source and block until it ends or ``stop`` is called."""
        return self._execute(max_frames=max_frames)

    def stop(self) -> None:
        """Request a running loop to stop; otherwise close resources immediately."""
        with self._lifecycle_lock:
            if self._closed:
                return
            if self._running:
                self._engine.request_stop()
                return
            self._closed = True
        try:
            self._engine.close()
        except EngineError as exc:
            raise VisionError("The session could not release all resources") from exc

    def reset_stream(self, stream_id: str) -> None:
        """Reset stateful provider state for a stream that has ended."""
        try:
            events = self._engine.perception_manager.reset_stream(stream_id)
            if events:
                self._engine.dispatch_temporal_events(events)
        except PerceptionError as exc:
            raise VisionError("The stream-specific detector state could not be reset") from exc

    def save_config(self, path: str | Path) -> Path:
        """Write this session's portable JSON configuration (callbacks are excluded)."""
        if not self._built_in_manager:
            raise InvalidConfigurationError("Custom detector managers cannot be serialized")
        destination = Path(path)
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(self.config.model_dump_json(indent=2), encoding="utf-8")
        except (OSError, TypeError, ValueError) as exc:
            raise InvalidConfigurationError("Could not save the vision configuration") from exc
        return destination

    def load_config(self, path: str | Path, *, provider: LocalJSONProvider | None = None,
                    parser: InstructionParser | None = None) -> "Vision":
        """Load a fresh session from JSON; existing callbacks and lifecycle are unchanged."""
        try:
            config = VisionConfig.model_validate_json(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            raise InvalidConfigurationError("Configuration file is unreadable or invalid") from exc
        return create(config=config, provider=provider, parser=parser)

    @property
    def callback_errors(self) -> tuple[str, ...]:
        return self._engine.callback_errors

    @property
    def dropped_events(self) -> int:
        return self._engine.dropped_events

    def _execute(self, *, max_frames: int | None,
                 on_frame: Callable[[object, SceneState], None] | None = None) -> int:
        if max_frames is not None and max_frames < 1:
            raise InvalidConfigurationError("max_frames must be positive")
        with self._lifecycle_lock:
            if self._closed:
                raise VisionError("This vision session has already stopped")
            if self._running:
                raise VisionError("This vision session is already running")
            self._running = True
        try:
            return self._engine.run(max_frames=max_frames, on_frame=on_frame)
        except UnsupportedInstructionError as exc:
            raise MissingDetectorError("A required detector is not available in this configuration") from exc
        except PerceptionError as exc:
            message = str(exc).casefold()
            if "video file does not exist" in message:
                raise InvalidConfigurationError(
                    f"The configured video file does not exist: {self.config.input_path}"
                ) from exc
            if "model file not found" in message:
                raise ModelUnavailableError(f"A required local perception model file is missing: {exc}") from exc
            if ("could not load" in message or "could not initialize" in message) and "model" in message:
                raise ModelUnavailableError(f"A local perception model could not be loaded: {exc}") from exc
            if self.config.input_kind == InputKind.CAMERA and ("camera" in message or "video source" in message):
                raise CameraUnavailableError("The configured camera or media source is unavailable") from exc
            if ("mediapipe tasks adapters require the optional 'mediapipe' dependency" in message
                    or "mediapipe holistic requires the optional 'mediapipe>=0.10.33' dependency" in message
                    or "installed mediapipe does not expose required holistic api" in message):
                raise MissingDetectorError(f"The required local MediaPipe runtime is unavailable: {exc}") from exc
            if "ultralytics" in message and ("optional dependency" in message or "not installed" in message):
                raise MissingDetectorError("Install the optional Ultralytics runtime in this environment") from exc
            raise VisionError("A local perception backend failed while processing input") from exc
        except EngineError as exc:
            cause = exc.__cause__
            if (self.config.input_kind == InputKind.CAMERA and isinstance(cause, PerceptionError)
                    and ("camera" in str(cause).casefold() or "video source" in str(cause).casefold())):
                raise CameraUnavailableError(
                    f"The configured camera failed while providing frames: {cause}"
                ) from exc
            raise VisionError("The vision pipeline could not continue; inspect debug diagnostics") from exc
        except Exception as exc:
            logger.error("Unexpected pipeline failure: %s", type(exc).__name__)
            raise VisionError("The vision pipeline encountered an unexpected failure") from exc
        finally:
            with self._lifecycle_lock:
                self._running = False
                self._closed = True
            try:
                self._engine.close()
            except EngineError as exc:
                logger.error("Resource shutdown reported an error: %s", exc)

    def _route_event(self, event: VisionEvent) -> None:
        with self._handler_lock:
            names = [event.name]
            # `condition_detected` is the convenient default subscription when a
            # compiled rule has no custom event_name (the engine then uses rule_id).
            if event.data.get("rule_id") == event.name and event.name != "condition_detected":
                names.append("condition_detected")
            handlers = tuple(callback for name in names for callback in self._handlers.get(name, ()))
        failures = []
        for callback in handlers:
            try:
                callback(event)
            except Exception as exc:
                failures.append(f"{type(exc).__name__}: {exc}")
        if failures:
            raise RuntimeError("One or more public event handlers failed: " + "; ".join(failures))


def create(instruction: str | RuleDefinition | None = None, *, rule: RuleDefinition | dict | None = None,
           source: OpenCVCameraSource | VideoFileSource | ImageSource | None = None,
           config: VisionConfig | dict | None = None,
           manager: PerceptionManager | None = None,
           provider: LocalJSONProvider | None = None,
           parser: InstructionParser | None = None) -> Vision:
    """Create a local vision session.

    Pass a registered :class:`PerceptionManager` with ``manager=`` to use custom
    providers. Its declared capabilities are validated before frame processing.
    """
    if provider is not None and parser is not None:
        raise InvalidConfigurationError("Pass either provider or parser, not both")
    try:
        if config is not None:
            if instruction is not None or rule is not None or source is not None:
                raise ValueError("config cannot be combined with instruction, rule, or source arguments")
            settings = config if isinstance(config, VisionConfig) else VisionConfig.model_validate(config)
        else:
            if isinstance(instruction, RuleDefinition):
                if rule is not None:
                    raise ValueError("Rule was provided twice")
                rule, instruction = instruction, None
            values = {"instruction": instruction, "rule": rule}
            values.update(_source_config(source))
            settings = VisionConfig(**values)
        if settings.rule is not None and not isinstance(settings.rule, RuleDefinition):
            settings = settings.model_copy(update={"rule": RuleDefinition.model_validate(settings.rule)})
    except ValidationError as exc:
        raise InvalidConfigurationError(f"The vision configuration is invalid: {exc}") from exc
    except (ValueError, TypeError) as exc:
        raise InvalidConfigurationError("The vision configuration is invalid") from exc

    built_in_manager = manager is None
    if manager is None:
        manager = _make_manager(settings)
    frame_source = source if source is not None else _make_source(settings)
    try:
        local_provider = provider or LocalLLMProvider(LocalModelConfig(
            model_path=settings.llm_model_path, endpoint=settings.llm_endpoint
        ))
    except (ValidationError, ValueError) as exc:
        raise InvalidConfigurationError("The local model configuration is invalid") from exc
    using_local_parser = parser is None and isinstance(local_provider, LocalLLMProvider)
    try:
        engine = VisionEngine(settings.instruction or (), perception_manager=manager,
                              parser=parser, provider=None if parser is not None else local_provider,
                              frame_source=frame_source, processing_hz=settings.processing_hz)
        if settings.rule is not None:
            engine.add_rule(settings.rule)
        if settings.debug:
            configure_logging("DEBUG")
            logger.debug("Created session: %s", ", ".join(engine.parser.capabilities.names()))
        return Vision(settings, engine, source=frame_source, built_in_manager=built_in_manager)
    except InstructionClarificationError as exc:
        raise ClarificationRequiredError(exc.question) from exc
    except UnsupportedInstructionError as exc:
        if settings.rule is not None:
            raise MissingDetectorError("A required detector is not available for this explicit rule") from exc
        raise UnsupportedDetectionError("The instruction requires a detection capability that is not available") from exc
    except EngineError as exc:
        if "Instruction did not compile" in str(exc):
            if using_local_parser:
                if not local_provider.config.model_path.is_file():
                    raise ModelUnavailableError("The configured local language model file is missing") from exc
                if not local_provider.check_connection().available:
                    raise LocalLLMUnavailableError("The local instruction compiler is unavailable") from exc
            raise InvalidInstructionError("The instruction could not be compiled into a supported rule") from exc
        raise InvalidConfigurationError("Could not create the configured vision session") from exc
    except (ValidationError, ValueError, TypeError) as exc:
        raise InvalidConfigurationError("The declarative rule or session configuration is invalid") from exc


def _source_config(source: object | None) -> dict:
    if source is None:
        return {}
    if isinstance(source, OpenCVCameraSource):
        return {"input_kind": InputKind.CAMERA, "camera_index": source.camera_index,
                "camera_width": source.width, "camera_height": source.height}
    if isinstance(source, VideoFileSource):
        return {"input_kind": InputKind.VIDEO, "input_path": source.path}
    if isinstance(source, ImageSource):
        return {"input_kind": InputKind.IMAGE, "input_path": source.path}
    raise ValueError("source must be uv.Camera, uv.Video, or uv.Image")


def _make_source(config: VisionConfig):
    if config.input_kind == InputKind.CAMERA:
        return Camera(config.camera_index, width=config.camera_width, height=config.camera_height)
    if config.input_kind == InputKind.VIDEO:
        return Video(config.input_path)
    return Image(config.input_path)


def _make_manager(config: VisionConfig) -> PerceptionManager:
    manager = PerceptionManager()
    if config.hand_feature_recognition:
        manager.enable_hand_feature_recognition(
            config.hand_feature_config, diagnostics=config.hand_feature_diagnostics)
    if config.hand_static_gestures:
        manager.enable_hand_gesture_recognition(
            config.hand_feature_config, diagnostics=config.hand_feature_diagnostics)
    if config.hand_temporal_gestures:
        manager.enable_temporal_hand_gesture_recognition(
            config.temporal_hand_gesture_config, diagnostics=config.hand_feature_diagnostics,
            feature_config=config.hand_feature_config)
    if config.hand_temporal_motion:
        manager.enable_temporal_hand_motion_recognition(config.temporal_hand_motion_config)
    if config.raised_hand_recognition:
        manager.enable_raised_hand_recognition(config.raised_hand_config)
    if config.temporal_pose_actions:
        manager.enable_temporal_pose_action_recognition(config.temporal_pose_action_config)
    paths = {"hands": config.hand_model_path, "face": config.face_model_path,
             "body": config.pose_model_path, "objects": config.object_model_path,
             "holistic": config.holistic_model_path}
    overrides = {item.backend: item for item in config.provider_backends or ()}
    modules = tuple(overrides) if config.provider_backends is not None else config.modules
    for module in modules:
        setting = overrides.get(module)
        if getattr(setting, "provider", None) == "ultralytics":
            from universal_vision.perception.adapters.ultralytics_yolo import (
                UltralyticsYOLOBackend, ultralytics_capabilities,
            )
            yolo_config = setting
            capabilities = ultralytics_capabilities(yolo_config)
            manager.register_factory(
                "ultralytics_yolo_object_detector",
                lambda validated: UltralyticsYOLOBackend(validated),
                provider="ultralytics",
                capabilities=capabilities,
                metadata={"model_name": yolo_config.model_path.name,
                          "source_identifier": str(yolo_config.model_path),
                          "version": "8.4.220", "device": yolo_config.device},
                config_model=type(yolo_config), configuration=yolo_config,
            )
            continue
        path = setting.model_path if setting else paths[module]
        threshold = setting.confidence_threshold if setting else config.confidence_threshold
        maximum = setting.max_entities if setting else config.max_entities
        delegate = setting.delegate if setting else config.delegate
        if module == "holistic":
            from universal_vision.perception.adapters.mediapipe_holistic import MediaPipeHolisticBackend
            holistic = MediaPipeHolisticBackend(path, confidence_threshold=threshold,
                                                 output_face_blendshapes=(setting.output_face_blendshapes if setting else False),
                                                 delegate=delegate)
            capabilities = holistic.get_capabilities()
            def factory(path=path, threshold=threshold, output_blendshapes=(setting.output_face_blendshapes if setting else False), delegate=delegate):
                from universal_vision.perception.adapters.mediapipe_holistic import MediaPipeHolisticBackend
                return MediaPipeHolisticBackend(path, confidence_threshold=threshold,
                                                output_face_blendshapes=output_blendshapes, delegate=delegate)
            manager.register_factory("mediapipe_holistic", factory, provider="mediapipe",
                                    capabilities=capabilities,
                                    metadata={"model_name": path.name, "source_identifier": str(path),
                                              "version": None, "device": delegate, "max_entities": 4,
                                              "max_subjects": 1})
            continue
        entity_type = {"hands": EntityType.HAND, "face": EntityType.FACE,
                       "body": EntityType.BODY, "objects": EntityType.OBJECT}[module]
        features = {
            "hands": {"hands.entities", "hands.tracking", "hands.landmarks", "hands.handedness", "hands.bounding_box"},
            "face": {"face.entities", "face.tracking", "face.landmarks", "face.blendshapes", "face.bounding_box"},
            "body": {"body.entities", "body.tracking", "body.landmarks", "body.visibility", "body.presence", "body.bounding_box"},
            "objects": {"objects.entities", "objects.tracking", "objects.classification", "objects.confidence", "objects.bounding_box"},
        }[module]
        capabilities = DetectorCapabilities(entity_types=frozenset({entity_type}), landmarks=True,
                                            bounding_boxes=True, classifications=module == "objects",
                                            max_entities=maximum, features=frozenset(features))
        def factory(module=module, path=path, threshold=threshold, maximum=maximum, delegate=delegate):
            # Keep native runtimes out of ordinary imports and instantiate only selected providers.
            from universal_vision.perception.adapters import mediapipe_tasks as adapters
            adapter = {"hands": adapters.MediaPipeHandLandmarker, "face": adapters.MediaPipeFaceLandmarker,
                       "body": adapters.MediaPipePoseLandmarker, "objects": adapters.MediaPipeObjectDetector}[module]
            return adapter(path, max_entities=maximum, confidence_threshold=threshold, delegate=delegate)
        backend_names = {"hands": "mediapipe_hand_landmarker", "face": "mediapipe_face_landmarker",
                         "body": "mediapipe_pose_landmarker", "objects": "mediapipe_object_detector"}
        manager.register_factory(backend_names[module], factory, provider="mediapipe", capabilities=capabilities,
                                metadata={"model_name": path.name, "source_identifier": str(path),
                                          "version": None, "device": delegate,
                                          "max_entities": maximum})
    return manager

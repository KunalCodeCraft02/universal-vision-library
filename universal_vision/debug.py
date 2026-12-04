"""Optional, non-mutating scene visualization and concise diagnostics."""

from collections import deque
from dataclasses import dataclass
from typing import Iterable

from universal_vision.perception.frames import Frame
from universal_vision.scene.scene_state import SceneState


@dataclass(frozen=True)
class PreviewOptions:
    show_boxes: bool = True
    show_landmarks: bool = True
    show_connections: bool = True
    show_labels: bool = True
    show_tracking_ids: bool = True
    show_confidence: bool = True
    show_fps: bool = True
    show_frame_number: bool = True
    show_face_mesh: bool = False
    show_hand_features: bool = False
    hand_panel_width: int = 380
    max_width: int = 1280
    max_height: int = 720

    def __post_init__(self) -> None:
        if self.max_width < 1 or self.max_height < 1 or self.hand_panel_width < 200:
            raise ValueError("Preview dimensions must be positive and hand_panel_width at least 200")


# Topologies use landmark names so partial observations stay safe. hand_21 and
# pose_33 use their standardized UVL adapter mappings. The dense face tessellation
# is read lazily from MediaPipe's published connection registry only when enabled.
# Unknown topology IDs draw points only; wholebody_133 is not currently produced.
LANDMARK_TOPOLOGIES: dict[str, tuple[tuple[str, str], ...]] = {
    "hand_21": (
        ("wrist", "thumb_cmc"), ("thumb_cmc", "thumb_mcp"), ("thumb_mcp", "thumb_ip"),
        ("thumb_ip", "thumb_tip"), ("wrist", "index_mcp"), ("index_mcp", "index_pip"),
        ("index_pip", "index_dip"), ("index_dip", "index_tip"), ("index_mcp", "middle_mcp"),
        ("middle_mcp", "middle_pip"), ("middle_pip", "middle_dip"), ("middle_dip", "middle_tip"),
        ("middle_mcp", "ring_mcp"), ("ring_mcp", "ring_pip"), ("ring_pip", "ring_dip"),
        ("ring_dip", "ring_tip"), ("ring_mcp", "pinky_mcp"), ("pinky_mcp", "pinky_pip"),
        ("pinky_pip", "pinky_dip"), ("pinky_dip", "pinky_tip"), ("wrist", "pinky_mcp"),
    ),
    "pose_33": (
        ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"), ("left_hip", "right_hip"),
        ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
        ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
        ("left_eye", "right_eye"), ("nose", "left_eye"), ("nose", "right_eye"),
    ),
    "face_478": (),
}


def fit_preview_canvas(image, max_width: int = 1280, max_height: int = 720):
    """Resize with a uniform scale and center padding into a fixed display canvas."""
    import cv2
    import numpy as np

    if max_width < 1 or max_height < 1:
        raise ValueError("Preview maximum dimensions must be positive")
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)
    resized_width = max(1, min(max_width, round(width * scale)))
    resized_height = max(1, min(max_height, round(height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if image.ndim == 2:
        canvas = np.zeros((max_height, max_width), dtype=image.dtype)
    else:
        canvas = np.zeros((max_height, max_width, image.shape[2]), dtype=image.dtype)
    x = (max_width - resized_width) // 2
    y = (max_height - resized_height) // 2
    canvas[y:y + resized_height, x:x + resized_width] = resized
    return canvas


def render_scene_overlay(frame: Frame, scene: SceneState, *, options: PreviewOptions = PreviewOptions(),
                         fps: float | None = None, frame_number: int | None = None):
    """Draw scene coordinates on a copy of the original frame, then fit for display."""
    import cv2
    import numpy as np

    image = np.asarray(frame.image).copy()
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif frame.color_space == "RGB":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]
    entities = {entity.entity_id: entity for entity in scene.entities}
    for observation in scene.observations:
        entity = entities.get(observation.entity_id)
        if entity is None:
            continue
        color = (40, 210, 70)
        if options.show_boxes and observation.bounding_box is not None:
            box = observation.bounding_box
            p1 = (round(box.x_min * width), round(box.y_min * height))
            p2 = (round(box.x_max * width), round(box.y_max * height))
            cv2.rectangle(image, p1, p2, color, 2)
        label_parts = []
        if options.show_labels:
            label_parts.append(entity.label or entity.entity_type.value)
        if options.show_tracking_ids and entity.tracking_id:
            label_parts.append(entity.tracking_id)
        if options.show_confidence and observation.confidence is not None:
            label_parts.append(f"{observation.confidence:.2f}")
        if label_parts:
            x = round(observation.bounding_box.x_min * width) if observation.bounding_box else 8
            y = round(observation.bounding_box.y_min * height) if observation.bounding_box else 20
            cv2.putText(image, " ".join(label_parts), (x, max(15, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)

        is_face = entity.entity_type.value == "face" or observation.landmark_topology == "face_478"
        draw_points = options.show_landmarks and (not is_face or options.show_face_mesh)
        points = {landmark.name: (round(landmark.x * width), round(landmark.y * height))
                  for landmark in observation.landmarks} if draw_points else {}
        for point in points.values():
            cv2.circle(image, point, 2 if not is_face else 1, (0, 220, 255), -1)
        edges = _topology_connections(observation.landmark_topology, options.show_face_mesh)
        if options.show_connections and edges:
            for first, second in edges:
                if first in points and second in points:
                    cv2.line(image, points[first], points[second], (255, 180, 40), 1)

    lines = []
    if options.show_fps and fps is not None:
        lines.append(f"FPS: {fps:.1f}")
    if options.show_frame_number and frame_number is not None:
        lines.append(f"Frame: {frame_number}")
    for index, line in enumerate(lines):
        cv2.putText(image, line, (8, 20 + index * 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    canvas = fit_preview_canvas(image, options.max_width, options.max_height)
    if options.show_hand_features:
        canvas = append_hand_feature_panel(canvas, scene, width=options.hand_panel_width)
    return canvas


def append_hand_feature_panel(canvas, scene: SceneState, *, width: int = 380):
    """Append a readable separate hand-state panel without covering the video."""
    import cv2
    import numpy as np

    height = canvas.shape[0]
    panel = np.full((height, width, 3), (18, 22, 28), dtype=canvas.dtype)
    # Subtle translucency over a uniform dark base keeps text contrast stable.
    panel = cv2.addWeighted(panel, .94, np.zeros_like(panel), .06, 0)
    cv2.line(panel, (0, 0), (0, height), (75, 85, 100), 2)
    cv2.putText(panel, "POSE / HAND FEATURE VALIDATION", (22, 38), cv2.FONT_HERSHEY_SIMPLEX,
                .62, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(panel, f"Timestamp: {scene.timestamp:.3f}s", (22, 68), cv2.FONT_HERSHEY_SIMPLEX,
                .52, (180, 195, 210), 1, cv2.LINE_AA)
    entities = {entity.entity_id: entity for entity in scene.entities}
    hands = [(entities[item.entity_id], item) for item in scene.observations
             if item.entity_id in entities and entities[item.entity_id].entity_type.value == "hand"]
    bodies = [(entities[item.entity_id], item) for item in scene.observations
              if item.entity_id in entities and entities[item.entity_id].entity_type.value in {"body", "person"}
              and isinstance(item.attributes.get("raised_hand_recognition"), dict)]
    if not hands and not bodies:
        cv2.putText(panel, "Hands detected: 0", (22, 118), cv2.FONT_HERSHEY_SIMPLEX,
                    .62, (190, 195, 205), 1, cv2.LINE_AA)
        cv2.putText(panel, "No hand landmarks in this frame", (22, 148), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (190, 195, 205), 1, cv2.LINE_AA)
    else:
        cv2.putText(panel, f"Hands detected: {len(hands)}", (22, 118), cv2.FONT_HERSHEY_SIMPLEX,
                    .54, (100, 235, 130), 1, cv2.LINE_AA)
    colors = {"EXTENDED": (100, 235, 130), "FOLDED": (80, 175, 255), "UNKNOWN": (175, 180, 190)}
    y = 154
    has_gesture_diagnostics = any(
        isinstance(observation.attributes.get("static_gestures"), dict)
        for _, observation in hands
    )
    has_temporal_gestures = any(
        isinstance(observation.attributes.get("temporal_gesture_recognition"), dict)
        for _, observation in hands
    )
    entry_height = 455 if has_temporal_gestures else 340 if has_gesture_diagnostics else 218
    entry_height = max(entry_height, 180) if bodies else entry_height
    available_entries = max(0, (height - y - 24) // entry_height)
    entries = [("body", entity, observation) for entity, observation in bodies]
    entries.extend(("hand", entity, observation) for entity, observation in hands)
    for number, (kind, entity, observation) in enumerate(entries[:available_entries], 1):
        if kind == "body":
            result = observation.attributes["raised_hand_recognition"]
            cv2.putText(panel, f"Person {number}  |  Tracking ID: {entity.tracking_id or 'Unavailable'}",
                        (22, y), cv2.FONT_HERSHEY_SIMPLEX, .45, (245, 245, 245), 1, cv2.LINE_AA)
            y += 28
            for label, key in (("Left hand", "left_hand"), ("Right hand", "right_hand")):
                side = result.get(key, {})
                cv2.putText(panel, f"{label}: {side.get('status', 'UNKNOWN')}", (25, y),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (125, 220, 245), 1, cv2.LINE_AA)
                y += 24
            cv2.putText(panel, f"Overall: {result.get('classification', 'UNKNOWN')}  "
                        f"{result.get('status', 'UNKNOWN')}", (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, (100, 235, 130) if result.get("classification") not in {"NONE", "UNKNOWN"}
                        else (175, 180, 190), 1, cv2.LINE_AA)
            y += 39
            continue
        states = observation.attributes.get("finger_states")
        if not isinstance(states, dict):
            states = {}
        handedness = observation.attributes.get("handedness") or "Unknown"
        track = entity.tracking_id or "Unavailable"
        cv2.putText(panel, f"Hand {number}  |  {str(handedness).title()}", (22, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .62, (245, 245, 245), 2, cv2.LINE_AA)
        y += 28
        cv2.putText(panel, f"Tracking ID: {track}", (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                    .43, (180, 195, 210), 1, cv2.LINE_AA)
        y += 29
        handedness_confidence = observation.attributes.get("handedness_confidence")
        confidence_text = (f"{handedness_confidence:.2f}"
                           if isinstance(handedness_confidence, (int, float))
                           else "unavailable")
        cv2.putText(panel, f"Detection confidence: "
                    f"{observation.confidence if observation.confidence is not None else 'unavailable'}",
                    (22, y), cv2.FONT_HERSHEY_SIMPLEX, .38, (180, 195, 210), 1, cv2.LINE_AA)
        y += 22
        cv2.putText(panel, f"Handedness confidence: {confidence_text}", (22, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, (180, 195, 210), 1, cv2.LINE_AA)
        y += 26
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            state = states.get(finger, "UNKNOWN")
            if state not in colors:
                state = "UNKNOWN"
            cv2.putText(panel, f"{finger.title():<8} {state}", (25, y),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, colors[state], 1, cv2.LINE_AA)
            y += 28
        y += 8
        motion = observation.attributes.get("temporal_hand_motion")
        if isinstance(motion, dict):
            cv2.putText(panel, f"Motion: {motion.get('state', 'UNKNOWN')}  "
                        f"turns={motion.get('direction_reversal_count', 0)}  "
                        f"amp={motion.get('measured_amplitude', 0):.2f} palm widths",
                        (22, y), cv2.FONT_HERSHEY_SIMPLEX, .4,
                        (100, 235, 130) if motion.get("state") == "WAVE_CONFIRMED" else (125, 220, 245),
                        1, cv2.LINE_AA)
            y += 22
        gesture_results = observation.attributes.get("static_gestures")
        if isinstance(gesture_results, dict):
            matches = [name for name, result in gesture_results.items()
                       if isinstance(result, dict) and result.get("status") == "MATCH"]
            overall = (f"{matches[0]} MATCH" if len(matches) == 1 else
                       "UNKNOWN" if any(isinstance(result, dict) and result.get("status") == "UNKNOWN"
                                        for result in gesture_results.values()) else "NO_MATCH")
            cv2.putText(panel, f"Static gesture: {overall}", (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .43, (125, 220, 245), 1, cv2.LINE_AA)
            y += 21
            for name in ("PEACE_SIGN", "POINTING", "OPEN_PALM"):
                result = gesture_results.get(name)
                if not isinstance(result, dict):
                    continue
                required = result.get("required_finger_states", {})
                required_text = ",".join(f"{finger[:1]}:{str(state)[:1]}" for finger, state in required.items())
                ignored = ",".join(result.get("ignored_fingers", ())) or "none"
                line = f"{name} {result.get('status', 'UNKNOWN')} [{required_text}] ignore:{ignored}"
                cv2.putText(panel, line[:58], (22, y), cv2.FONT_HERSHEY_SIMPLEX,
                            .30, (185, 195, 210), 1, cv2.LINE_AA)
                y += 17
        temporal = observation.attributes.get("temporal_gesture_recognition")
        if isinstance(temporal, dict):
            current = temporal.get("current_gesture") or "NO_GESTURE"
            pending = temporal.get("pending_candidate") or "none"
            cv2.putText(panel, f"Temporal: {current}  stable={temporal.get('stable', False)}",
                        (22, y), cv2.FONT_HERSHEY_SIMPLEX, .40, (125, 220, 245), 1, cv2.LINE_AA)
            y += 21
            cv2.putText(panel, f"Pending: {pending} ({temporal.get('consecutive_observations', 0)})",
                        (22, y), cv2.FONT_HERSHEY_SIMPLEX, .39, (185, 195, 210), 1, cv2.LINE_AA)
            y += 21
            cv2.putText(panel, f"Hold: {temporal.get('hold_duration_seconds', 0.0):.2f}s",
                        (22, y), cv2.FONT_HERSHEY_SIMPLEX, .39, (185, 195, 210), 1, cv2.LINE_AA)
            y += 21
            recent = temporal.get("events", [])
            event_names = ", ".join(item.get("event_type", "") for item in recent if isinstance(item, dict))
            cv2.putText(panel, f"Events: {event_names or 'none'}"[:58],
                        (22, y), cv2.FONT_HERSHEY_SIMPLEX, .34, (100, 235, 130), 1, cv2.LINE_AA)
            y += 24
        y += 13
    extra = len(entries) - min(len(entries), available_entries)
    if extra:
        cv2.putText(panel, f"+ {extra} additional hand(s)", (22, height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (190, 195, 205), 1, cv2.LINE_AA)
    return np.concatenate((canvas, panel), axis=1)


def _topology_connections(topology: str | None, show_face_mesh: bool):
    if topology == "face_478" and show_face_mesh:
        try:
            import mediapipe as mp

            connections = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
            return tuple((f"landmark_{first}", f"landmark_{second}")
                         for first, second in connections)
        except (ImportError, AttributeError):
            return ()
    return LANDMARK_TOPOLOGIES.get(topology or ())


@dataclass(frozen=True)
class DebugSnapshot:
    camera_active: bool
    detector_status: tuple[tuple[str, bool], ...]
    scene: SceneState
    rule_lines: tuple[str, ...] = ()
    event_lines: tuple[str, ...] = ()
    fps: float | None = None
    latency_ms: float | None = None

    def format(self) -> str:
        lines = [f"Camera: {'ACTIVE' if self.camera_active else 'INACTIVE'}"]
        lines.extend(f"{name.replace('_', ' ').title()} detector: {'ACTIVE' if active else 'DISABLED'}"
                     for name, active in self.detector_status)
        for entity in self.scene.entities:
            obs = next((o for o in self.scene.observations if o.entity_id == entity.entity_id), None)
            lines.append(f"\nEntity: {entity.tracking_id or entity.entity_id}")
            if obs:
                for key, value in obs.attributes.items():
                    lines.append(f"{key.replace('_', ' ').title()}: {value}")
                if obs.confidence is not None:
                    lines.append(f"Confidence: {obs.confidence:.2f}")
        lines.extend(self.rule_lines)
        lines.extend(self.event_lines)
        if self.fps is not None:
            lines.append(f"FPS: {self.fps:.1f}")
        if self.latency_ms is not None:
            lines.append(f"Processing latency: {self.latency_ms:.1f} ms")
        return "\n".join(lines)


class DebugVisualizer:
    """Draws on a copy of the source frame; OpenCV is imported only when used."""

    def __init__(self, event_history: int = 20) -> None:
        self.events: deque[str] = deque(maxlen=event_history)

    def render(self, frame: Frame, snapshot: DebugSnapshot, *, options: PreviewOptions = PreviewOptions()):
        import cv2

        image = render_scene_overlay(frame, snapshot.scene, options=options, fps=snapshot.fps)
        for index, line in enumerate(snapshot.format().splitlines()[:8]):
            cv2.putText(image, line, (8, 20 + index * 18), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, (255, 255, 255), 1)
        return image


def rule_debug_lines(rule_id: str, results: Iterable[object]) -> tuple[str, ...]:
    lines = []
    for result in results:
        lines.append(f"Rule: {rule_id}")
        for index, condition in enumerate(result.debug, 1):
            if ":duration=" in condition:
                lines.append(f"Duration: {condition.rsplit('=', 1)[-1]}")
                continue
            lines.append(f"Condition {index}: {'PASS' if condition.rsplit('=', 1)[-1] == 'True' else 'FAIL'} ({condition})")
        lines.append(f"Event: {'TRIGGERED' if result.triggered else 'NOT TRIGGERED'}")
    return tuple(lines)

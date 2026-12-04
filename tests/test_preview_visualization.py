from types import SimpleNamespace

import numpy as np

from universal_vision.debug import PreviewOptions, fit_preview_canvas, render_scene_overlay
from universal_vision.perception.frames import Frame
from universal_vision.rules.compiler import compile_rule
from universal_vision.rules.evaluator import RuleEvaluator
from universal_vision.rules.schema import RuleDefinition
from universal_vision.scene.entities import Entity, EntityType
from universal_vision.scene.observations import BoundingBox, Landmark, Observation
from universal_vision.scene.scene_state import SceneState


class FakeCV:
    INTER_AREA = 1
    INTER_LINEAR = 2
    COLOR_GRAY2BGR = 3
    COLOR_RGB2BGR = 4
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 1

    def __init__(self):
        self.rectangles = []
        self.circles = []
        self.lines = []
        self.text = []

    def resize(self, image, size, interpolation=None):
        width, height = size
        ys = np.minimum((np.arange(height) * image.shape[0] / height).astype(int), image.shape[0] - 1)
        xs = np.minimum((np.arange(width) * image.shape[1] / width).astype(int), image.shape[1] - 1)
        return image[ys[:, None], xs[None, :]].copy()

    def cvtColor(self, image, code):
        if code == self.COLOR_RGB2BGR:
            return image[..., ::-1].copy()
        return np.repeat(image[..., None], 3, axis=2)

    def rectangle(self, image, p1, p2, color, thickness):
        self.rectangles.append((p1, p2))
        image[p1[1], p1[0]] = color

    def circle(self, image, point, radius, color, thickness):
        self.circles.append(point)
        image[point[1], point[0]] = color

    def line(self, image, p1, p2, color, thickness):
        self.lines.append((p1, p2))

    def putText(self, *args):
        self.text.append(args[1])

    def addWeighted(self, first, alpha, second, beta, gamma):
        return first.copy()


def test_landscape_fits_without_distortion_or_padding(monkeypatch):
    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    image = np.ones((1080, 1920, 3), dtype=np.uint8)
    fitted = fit_preview_canvas(image, 1280, 720)
    assert fitted.shape == (720, 1280, 3)
    assert np.all(fitted == 1)


def test_portrait_fit_uses_centered_side_padding(monkeypatch):
    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    image = np.ones((1200, 600, 3), dtype=np.uint8)
    fitted = fit_preview_canvas(image, 400, 300)
    active = np.where(fitted[150, :, 0] != 0)[0]
    assert fitted.shape == (300, 400, 3)
    assert (active[0], active[-1]) == (125, 274)
    assert np.count_nonzero(fitted[:, :125]) == 0
    assert np.count_nonzero(fitted[:, 275:]) == 0


def test_square_fit_uses_top_and_bottom_padding(monkeypatch):
    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    fitted = fit_preview_canvas(np.ones((100, 100, 3), dtype=np.uint8), 200, 100)
    assert fitted.shape == (100, 200, 3)
    assert np.where(fitted[50, :, 0] != 0)[0][[0, -1]].tolist() == [50, 149]


def _scene_and_frame():
    frame = Frame(np.zeros((100, 200, 3), dtype=np.uint8), "preview", 0.0, color_space="BGR")
    entity = Entity(entity_id="hand:preview:1", entity_type=EntityType.HAND,
                    tracking_id="track-1", label="left")
    observation = Observation(
        entity_id=entity.entity_id, timestamp=0.0, confidence=.8, source="fake",
        bounding_box=BoundingBox(x_min=.25, y_min=.2, x_max=.75, y_max=.8),
        landmarks=(Landmark(name="wrist", x=.5, y=.5),), landmark_topology="hand_21",
    )
    scene = SceneState(frame_id="preview", timestamp=0.0, entities=(entity,), observations=(observation,))
    return frame, scene


def test_boxes_and_landmarks_are_drawn_in_original_coordinates_without_mutation(monkeypatch):
    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    frame, scene = _scene_and_frame()
    original = frame.image.copy()
    fitted = render_scene_overlay(frame, scene, options=PreviewOptions(max_width=400, max_height=300))
    assert cv.rectangles == [((50, 20), (150, 80))]
    assert cv.circles == [(100, 50)]
    assert fitted.shape == (300, 400, 3)
    assert tuple(fitted[90, 100]) == (40, 210, 70)
    assert tuple(fitted[150, 200]) == (0, 220, 255)
    assert np.array_equal(frame.image, original)
    assert scene.observations[0].landmarks[0].x == .5


def test_unknown_topology_is_safe_and_does_not_guess_connections(monkeypatch):
    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    frame, scene = _scene_and_frame()
    observation = scene.observations[0].model_copy(update={"landmark_topology": "provider_unknown_17"})
    scene = scene.model_copy(update={"observations": (observation,)})
    render_scene_overlay(frame, scene, options=PreviewOptions(max_width=200, max_height=100))
    assert cv.lines == []


def test_face_mesh_is_opt_in_and_uses_upstream_connection_registry(monkeypatch):
    import sys

    cv = FakeCV()
    monkeypatch.setitem(sys.modules, "cv2", cv)
    connections = SimpleNamespace(FACE_LANDMARKS_TESSELATION=((0, 1), (1, 2)))
    fake_mp = SimpleNamespace(tasks=SimpleNamespace(vision=SimpleNamespace(
        FaceLandmarksConnections=connections)))
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    frame = Frame(np.zeros((100, 100, 3), dtype=np.uint8), "face", 0.0)
    entity = Entity(entity_id="face-1", entity_type=EntityType.FACE, tracking_id="face-track")
    landmarks = tuple(Landmark(name=f"landmark_{index}", x=(index % 20) / 20,
                               y=(index // 20) / 24) for index in range(478))
    observation = Observation(entity_id="face-1", timestamp=0, source="face",
                              landmarks=landmarks, landmark_topology="face_478")
    scene = SceneState(frame_id="face", timestamp=0, entities=(entity,), observations=(observation,))
    render_scene_overlay(frame, scene, options=PreviewOptions(max_width=100, max_height=100))
    assert cv.lines == []
    render_scene_overlay(frame, scene, options=PreviewOptions(show_face_mesh=True,
                                                               max_width=100, max_height=100))
    assert len(cv.lines) == 2


def test_registered_hand_and_body_topologies_draw_only_declared_connections(monkeypatch):
    from universal_vision.debug import LANDMARK_TOPOLOGIES

    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    frame = Frame(np.zeros((200, 200, 3), dtype=np.uint8), "skeleton", 0.0)
    entities, observations = [], []
    for entity_type, topology, index in ((EntityType.HAND, "hand_21", 0),
                                         (EntityType.BODY, "pose_33", 1)):
        entity_id = f"skeleton-{index}"
        entities.append(Entity(entity_id=entity_id, entity_type=entity_type))
        names = {name for edge in LANDMARK_TOPOLOGIES[topology] for name in edge}
        landmarks = tuple(Landmark(name=name, x=(offset % 10) / 10,
                                   y=(offset // 10) / 10)
                          for offset, name in enumerate(sorted(names)))
        observations.append(Observation(entity_id=entity_id, timestamp=0, source="fixture",
                                        landmarks=landmarks, landmark_topology=topology))
    scene = SceneState(frame_id="skeleton", timestamp=0, entities=tuple(entities),
                       observations=tuple(observations))
    render_scene_overlay(frame, scene, options=PreviewOptions(show_boxes=False, show_labels=False,
                                                               show_tracking_ids=False,
                                                               max_width=200, max_height=200))
    assert len(cv.lines) == sum(len(LANDMARK_TOPOLOGIES[key]) for key in ("hand_21", "pose_33"))


def test_preview_render_does_not_change_rule_results_or_detection_coordinates(monkeypatch):
    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    frame, scene = _scene_and_frame()
    rule = compile_rule(RuleDefinition(rule_id="hand_visible", condition={
        "kind": "CONDITION", "operator": "ENTITY_PRESENT", "entity_type": "hand",
    }))
    before = RuleEvaluator().evaluate(rule, scene)
    render_scene_overlay(frame, scene, options=PreviewOptions(max_width=320, max_height=180))
    after = RuleEvaluator().evaluate(rule, scene)
    assert before == after
    assert scene.observations[0].bounding_box.x_min == .25
    assert scene.observations[0].landmarks[0].x == .5


def test_hand_validation_panel_is_separate_and_preserves_unknown_labels(monkeypatch):
    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    frame, scene = _scene_and_frame()
    states = {"thumb": "UNKNOWN", "index": "EXTENDED", "middle": "FOLDED",
              "ring": "UNKNOWN", "pinky": "EXTENDED"}
    observation = scene.observations[0].model_copy(update={
        "attributes": {"handedness": "left", "finger_states": states},
    })
    scene = scene.model_copy(update={"observations": (observation,)})
    base = render_scene_overlay(frame, scene, options=PreviewOptions(max_width=200, max_height=720))
    combined = render_scene_overlay(frame, scene, options=PreviewOptions(
        show_hand_features=True, max_width=200, max_height=720))
    assert combined.shape == (720, 580, 3)
    assert np.array_equal(combined[:, :200], base)
    assert "Hand 1  |  Left" in cv.text
    assert "Tracking ID: track-1" in cv.text
    assert "Thumb    UNKNOWN" in cv.text
    assert "Index    EXTENDED" in cv.text


def test_hand_panel_reports_empty_and_positive_detection_counts_and_confidence(monkeypatch):
    cv = FakeCV()
    monkeypatch.setitem(__import__("sys").modules, "cv2", cv)
    frame, scene = _scene_and_frame()
    render_scene_overlay(frame, scene.model_copy(update={"entities": (), "observations": ()}),
                         options=PreviewOptions(show_hand_features=True, max_width=200, max_height=720))
    assert "Hands detected: 0" in cv.text
    assert "No hand landmarks in this frame" in cv.text

    observation = scene.observations[0].model_copy(update={
        "confidence": None,
        "attributes": {"handedness": "left", "handedness_confidence": .93},
    })
    positive = scene.model_copy(update={"observations": (observation,)})
    render_scene_overlay(frame, positive, options=PreviewOptions(
        show_hand_features=True, max_width=200, max_height=720))
    assert "Hands detected: 1" in cv.text
    assert "Detection confidence: unavailable" in cv.text
    assert "Handedness confidence: 0.93" in cv.text

"""Explicit, inspectable perception feature registry used by semantic validation."""

from dataclasses import dataclass

from universal_vision.ai.models import PerceptionModule
from universal_vision.perception.manager import PerceptionManager
from universal_vision.scene.entities import EntityType


@dataclass(frozen=True)
class Capability:
    name: str
    module: PerceptionModule
    description: str


_ENTITY_FEATURE = {
    EntityType.HAND: "hands.entities",
    EntityType.FACE: "face.entities",
    EntityType.BODY: "body.entities",
    EntityType.PERSON: "body.entities",
    EntityType.OBJECT: "objects.entities",
    EntityType.UNKNOWN: "unknown.entities",
}

_MODULE_BY_PREFIX = {
    "hands": PerceptionModule.HANDS,
    "hand": PerceptionModule.HANDS,
    "face": PerceptionModule.FACE,
    "body": PerceptionModule.BODY,
    "person": PerceptionModule.BODY,
    "objects": PerceptionModule.OBJECTS,
    "object": PerceptionModule.OBJECTS,
    "relationships": PerceptionModule.RELATIONSHIPS,
}


class CapabilityRegistry:
    """Capabilities are opt-in declarations; absence means unsupported."""

    def __init__(self) -> None:
        self._capabilities: dict[str, Capability] = {}

    def register(self, name: str, module: PerceptionModule | str, description: str) -> None:
        if not name or "." not in name or not description:
            raise ValueError("Capability name must be namespaced and include a description")
        feature_module = self.module_for_feature(name)
        declared_module = PerceptionModule(module)
        if feature_module != declared_module:
            raise ValueError(f"Capability {name!r} belongs to module {feature_module.value!r}")
        if name in self._capabilities:
            raise ValueError(f"Capability {name!r} is already registered")
        self._capabilities[name] = Capability(name, declared_module, description)

    def has(self, name: str) -> bool:
        return name in self._capabilities

    def get(self, name: str) -> Capability:
        return self._capabilities[name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._capabilities))

    def modules(self) -> tuple[PerceptionModule, ...]:
        return tuple(sorted({item.module for item in self._capabilities.values()}, key=lambda x: x.value))

    def describe(self) -> tuple[dict[str, str], ...]:
        return tuple({"name": item.name, "module": item.module.value, "description": item.description}
                     for item in sorted(self._capabilities.values(), key=lambda item: item.name))

    @classmethod
    def builtin_mediapipe(cls) -> "CapabilityRegistry":
        """Catalog only features currently emitted by UVL's four MediaPipe adapters."""
        available = {
            PerceptionModule.HANDS: {
                "hands.entities", "hands.tracking", "hands.landmarks", "hands.handedness", "hands.bounding_box",
            },
            PerceptionModule.FACE: {
                "face.entities", "face.tracking", "face.landmarks", "face.blendshapes", "face.bounding_box",
            },
            PerceptionModule.BODY: {
                "body.entities", "body.tracking", "body.landmarks", "body.visibility", "body.presence", "body.bounding_box",
            },
            PerceptionModule.OBJECTS: {
                "objects.entities", "objects.tracking", "objects.classification", "objects.confidence", "objects.bounding_box",
            },
        }
        registry = cls()
        for module, features in available.items():
            for feature in sorted(features):
                registry.register(feature, module, f"Emitted by the UVL MediaPipe {module.value} adapter")
        return registry

    @staticmethod
    def module_for_feature(name: str) -> PerceptionModule:
        prefix = name.split(".", 1)[0]
        try:
            return _MODULE_BY_PREFIX[prefix]
        except KeyError as exc:
            raise ValueError(f"Unknown capability namespace in {name!r}") from exc

    @classmethod
    def from_perception_manager(cls, manager: PerceptionManager, *, enabled_only: bool = True) -> "CapabilityRegistry":
        registry = cls()
        names = manager.enabled_names if enabled_only else manager.names()
        for name in names:
            for feature in manager.get_capabilities(name).features:
                if registry.has(feature):
                    continue
                registry.register(feature, cls.module_for_feature(feature),
                                  f"Provided by enabled detector {name}")
        if manager.hand_feature_recognition_available:
            registry.register("hands.finger_states", PerceptionModule.HANDS,
                              "Computed deterministically from supported hand_21 landmarks")
        if manager.hand_gesture_recognition_available:
            registry.register("hands.static_gestures", PerceptionModule.HANDS,
                              "Computed deterministically from recognized hand_21 finger states; supports PEACE_SIGN, POINTING, OPEN_PALM")
        if manager.temporal_hand_gesture_recognition_available:
            registry.register("hands.temporal_gestures", PerceptionModule.HANDS,
                              "Debounced and timed states/events over the supported static hand gestures")
        if getattr(manager, "temporal_hand_motion_recognition_available", False):
            registry.register("hands.temporal_motion", PerceptionModule.HANDS,
                              "Deterministic WAVING recognition from standardized hand_21 landmark motion")
        if manager.raised_hand_recognition_available:
            registry.register("body.raised_hands", PerceptionModule.BODY,
                              "Computed deterministically from pose_33 wrist-to-shoulder geometry; supports LEFT, RIGHT, BOTH, NONE")
        if getattr(manager, "temporal_pose_action_recognition_active", False) and manager.raised_hand_recognition_available:
            registry.register("body.temporal_pose_actions", PerceptionModule.BODY,
                              "Debounced raising and lowering transitions over raised-hand states")
        return registry


def entity_feature(entity_type: EntityType | None) -> str | None:
    return _ENTITY_FEATURE.get(entity_type) if entity_type is not None else None

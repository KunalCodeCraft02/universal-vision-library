"""Named callback registry; only developer-supplied callables are invoked."""

from collections.abc import Callable

from universal_vision.core.registry import ComponentRegistry
from universal_vision.events.models import VisionEvent

EventCallback = Callable[[VisionEvent], None]


class EventRegistry:
    def __init__(self) -> None:
        self._callbacks: ComponentRegistry[EventCallback] = ComponentRegistry()

    def register(self, name: str, callback: EventCallback, *, replace: bool = False) -> None:
        self._callbacks.register(name, callback, replace=replace)

    def get(self, name: str) -> EventCallback:
        return self._callbacks.get(name)

    def names(self) -> tuple[str, ...]:
        return self._callbacks.names()

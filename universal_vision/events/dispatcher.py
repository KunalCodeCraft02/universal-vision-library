"""Synchronous, ordered callback delivery with collected failures."""

from collections.abc import Iterable

from universal_vision.events.models import DispatchReport, VisionEvent
from universal_vision.events.registry import EventRegistry


class EventDispatcher:
    def __init__(self, registry: EventRegistry) -> None:
        self._registry = registry

    def dispatch(self, callback_names: Iterable[str], event: VisionEvent) -> DispatchReport:
        delivered = 0
        errors: list[str] = []
        for name in callback_names:
            callback = self._registry.get(name)
            try:
                callback(event)
                delivered += 1
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        return DispatchReport(delivered=delivered, failed=len(errors), errors=tuple(errors))

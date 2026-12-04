"""Small named component registry with duplicate protection."""

from typing import Generic, TypeVar

from universal_vision.core.exceptions import RegistrationError, UnknownComponentError

T = TypeVar("T")


class ComponentRegistry(Generic[T]):
    def __init__(self) -> None:
        self._items: dict[str, T] = {}

    def register(self, name: str, component: T, *, replace: bool = False) -> None:
        if not name or not name.strip():
            raise RegistrationError("Component name must not be empty")
        if name in self._items and not replace:
            raise RegistrationError(f"Component {name!r} is already registered")
        self._items[name] = component

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError as exc:
            raise UnknownComponentError(name) from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))

    def unregister(self, name: str) -> T:
        try:
            return self._items.pop(name)
        except KeyError as exc:
            raise UnknownComponentError(name) from exc

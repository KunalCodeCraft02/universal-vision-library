"""Provider-agnostic lazy backend registration primitives."""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel
from universal_vision.perception.models import DetectorCapabilities


class LazyPerceptionBackend:
    """Backend facade exposing declared capabilities before construction."""

    def __init__(self, name: str, provider: str, factory: Callable[..., object],
                 capabilities: DetectorCapabilities, metadata: dict[str, Any] | None = None,
                 config: BaseModel | None = None) -> None:
        self._name = name
        self.provider = provider
        self._factory = factory
        self._capabilities = capabilities
        self.metadata = {"provider": provider, **(metadata or {})}
        self._config = config
        self._backend: object | None = None
        self._closed = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def initialized(self) -> bool:
        return self._backend is not None

    def get_capabilities(self) -> DetectorCapabilities:
        return self._capabilities

    def initialize(self) -> None:
        if self._closed:
            self._closed = False
        if self._backend is None:
            backend = self._factory(self._config) if self._config is not None else self._factory()
            if getattr(backend, "name", None) != self._name:
                raise ValueError(f"Factory for {self._name!r} returned a backend with a different name")
            if backend.get_capabilities() != self._capabilities:
                raise ValueError(f"Factory for {self._name!r} returned capabilities different from its declaration")
            backend.initialize()
            self._backend = backend

    def detect(self, frame: Any) -> object:
        return self._ready().detect(frame)

    def process_frame(self, frame: Any):
        return self._ready().process_frame(frame)

    def close(self) -> None:
        if self._closed:
            return
        backend, self._backend = self._backend, None
        self._closed = True
        if backend is not None:
            backend.close()

    def reset_stream(self, stream_id: str) -> None:
        if self._backend is not None:
            reset = getattr(self._backend, "reset_stream", None)
            if callable(reset):
                reset(stream_id)

    def _ready(self):
        if self._backend is None:
            raise RuntimeError(f"Backend {self._name!r} is not initialized")
        return self._backend

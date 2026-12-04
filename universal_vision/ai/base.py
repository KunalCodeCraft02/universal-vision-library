"""Local parser protocol. This package contains no inference runtime."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class LocalJSONProvider(Protocol):
    def check_connection(self): ...

    def generate_json(self, *, system_prompt: str, user_prompt: str, response_schema: dict) -> str:
        """Return raw JSON text from the configured local inference server."""
        ...

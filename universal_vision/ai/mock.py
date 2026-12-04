"""Deterministic test provider; never used as a runtime fallback."""

from collections import deque

from universal_vision.ai.models import ConnectionStatus


class MockLLMProvider:
    def __init__(self, responses: list[str] | tuple[str, ...]) -> None:
        self._responses = deque(responses)
        self.requests: list[dict] = []

    def check_connection(self) -> ConnectionStatus:
        return ConnectionStatus(available=True, endpoint="mock://local", model_id="mock-test-provider")

    def generate_json(self, *, system_prompt: str, user_prompt: str, response_schema: dict) -> str:
        self.requests.append({"system_prompt": system_prompt, "user_prompt": user_prompt,
                              "response_schema": response_schema})
        if not self._responses:
            raise RuntimeError("Mock provider has no queued response; this is not an inference fallback")
        return self._responses.popleft()

"""Loopback-only llama.cpp server provider using the standard library HTTP client."""

from ipaddress import ip_address
import json
from pathlib import Path
import socket
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, Field

from universal_vision.ai.models import ConnectionStatus
from universal_vision.core.exceptions import ProviderConnectionError, ProviderResponseError


class LocalModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_path: Path = Path("models/SmolLM2-135M-Instruct-Q3_K_M.gguf")
    endpoint: str = "http://127.0.0.1:8080/v1"
    timeout_seconds: float = Field(default=20.0, gt=0, le=300)
    generation_timeout_seconds: float = Field(default=120.0, gt=0, le=1800)
    max_tokens: int = Field(default=192, ge=64, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int = 42

    def validated_endpoint(self) -> str:
        parsed = urlparse(self.endpoint)
        if (parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise ValueError("Local llama.cpp endpoint must be an unauthenticated http URL")
        hostname = parsed.hostname.casefold()
        loopback = hostname == "localhost"
        try:
            loopback = loopback or ip_address(hostname).is_loopback
        except ValueError:
            pass
        if not loopback:
            raise ValueError("LocalLLMProvider permits loopback endpoints only; remote inference is disabled")
        if not parsed.path.rstrip("/").endswith("/v1"):
            raise ValueError("llama.cpp endpoint path must end in /v1")
        return self.endpoint.rstrip("/")


class _NoRedirectHandler(HTTPRedirectHandler):
    """A local endpoint cannot redirect inference traffic to a remote host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LocalLLMProvider:
    """Calls only a local llama.cpp server; no API key or cloud fallback exists."""

    def __init__(self, config: LocalModelConfig | None = None) -> None:
        self.config = config or LocalModelConfig()
        self.endpoint = self.config.validated_endpoint()
        # Ignore HTTP(S)_PROXY environment variables even for loopback requests.
        self._opener = build_opener(ProxyHandler({}), _NoRedirectHandler())
        self._connected_model_id: str | None = None
        self.last_generation_metadata: dict = {}

    def check_connection(self) -> ConnectionStatus:
        if not self.config.model_path.is_file():
            return ConnectionStatus(available=False, endpoint=self.endpoint,
                                   error=f"Local GGUF model file not found: {self.config.model_path}")
        try:
            data = self._request("GET", f"{self.endpoint}/models", None, self.config.timeout_seconds)
            models = data.get("data")
            if not isinstance(models, list) or not models or not isinstance(models[0], dict) or not models[0].get("id"):
                raise ProviderResponseError("llama.cpp /v1/models response did not include a loaded model ID")
            self._connected_model_id = str(models[0]["id"])
            return ConnectionStatus(available=True, endpoint=self.endpoint, model_id=self._connected_model_id)
        except (ProviderResponseError, ProviderConnectionError) as exc:
            return ConnectionStatus(available=False, endpoint=self.endpoint, error=str(exc))

    def server_info(self) -> dict:
        """Return non-sensitive build/template metadata from llama.cpp /props."""
        root = self.endpoint[:-3].rstrip("/")
        props = self._request("GET", f"{root}/props", None, self.config.timeout_seconds)
        template_caps = props.get("chat_template_caps")
        return {
            "server": "llama.cpp",
            "build_info": props.get("build_info"),
            "chat_template": props.get("chat_template"),
            "supports_system_role": (template_caps.get("supports_system_role")
                                      if isinstance(template_caps, dict) else None),
            "model_ftype": props.get("model_ftype"),
            "context_length": (props.get("default_generation_settings", {}).get("n_ctx")
                               or props.get("n_ctx")),
        }

    def generate_json(self, *, system_prompt: str, user_prompt: str, response_schema: dict) -> str:
        self.last_generation_metadata = {}
        status = self.check_connection()
        if not status.available or not status.model_id:
            raise ProviderConnectionError(status.error or "Local llama.cpp model is unavailable")
        payload = {
            "model": status.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "seed": self.config.seed,
            "max_tokens": self.config.max_tokens,
            "stream": False,
            "response_format": {"type": "json_schema", "schema": response_schema},
        }
        try:
            response = self._request("POST", f"{self.endpoint}/chat/completions", payload,
                                     self.config.generation_timeout_seconds)
        except ProviderConnectionError:
            raise
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderResponseError("llama.cpp response did not contain a completion choice")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        self.last_generation_metadata = {
            "finish_reason": choices[0].get("finish_reason"),
            "usage": response.get("usage") if isinstance(response.get("usage"), dict) else None,
        }
        if not isinstance(content, str) or not content.strip():
            raise ProviderResponseError("llama.cpp returned empty or non-text message content")
        return content

    def _request(self, method: str, url: str, payload: dict | None, timeout: float) -> dict:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else None
        request = Request(url, data=body, method=method,
                          headers={"Accept": "application/json", "Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise ProviderResponseError(f"Local llama.cpp HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, socket.timeout, OSError) as exc:
            raise ProviderConnectionError(f"Could not reach local llama.cpp server at {self.endpoint}: {exc}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderResponseError(f"Local llama.cpp returned invalid JSON: {exc}") from exc
        if not isinstance(result, dict):
            raise ProviderResponseError("Local llama.cpp response root must be a JSON object")
        return result

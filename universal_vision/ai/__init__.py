"""Local natural-language instruction compiler."""

from universal_vision.ai.capabilities import Capability, CapabilityRegistry
from universal_vision.ai.mock import MockLLMProvider
from universal_vision.ai.models import (CompilationDisposition, CompilationResult, ConnectionStatus,
                                        InstructionResponse, PerceptionModule)
from universal_vision.ai.parser import InstructionParser
from universal_vision.ai.prompt import SystemPromptManager
from universal_vision.ai.provider import LocalLLMProvider, LocalModelConfig

__all__ = [
    "Capability", "CapabilityRegistry", "CompilationDisposition", "CompilationResult", "ConnectionStatus",
    "InstructionParser", "InstructionResponse", "LocalLLMProvider", "LocalModelConfig", "MockLLMProvider",
    "PerceptionModule", "SystemPromptManager",
]

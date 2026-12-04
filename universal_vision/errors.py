"""Stable public exceptions; implementation-specific errors stay internal."""


class VisionError(Exception):
    """Base exception for public UVL operations."""


class ModelUnavailableError(VisionError):
    """A requested local language or perception model asset is unavailable."""


class LocalLLMUnavailableError(ModelUnavailableError):
    """The local llama.cpp server or configured GGUF is unavailable."""


class InvalidInstructionError(VisionError):
    """The instruction could not be compiled into a valid rule."""


class ClarificationRequiredError(InvalidInstructionError):
    """The natural-language request is missing information."""

    def __init__(self, question: str) -> None:
        self.question = question
        super().__init__(question)


class UnsupportedDetectionError(VisionError):
    """The requested operation is not supported by configured detectors."""


class MissingDetectorError(ModelUnavailableError):
    """No configured detector can provide a rule's required feature."""


class CameraUnavailableError(VisionError):
    """The configured camera could not be opened or used."""


class InvalidCallbackError(VisionError):
    """A callback registration or removal request is invalid."""


class InvalidConfigurationError(VisionError):
    """A public configuration is invalid or cannot be loaded/saved."""


class PreviewUnavailableError(VisionError):
    """A graphical preview cannot be opened in this environment."""

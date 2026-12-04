"""Stable exception hierarchy for public UVL operations."""


class UniversalVisionError(Exception):
    """Base class for expected library errors."""


class ConfigurationError(UniversalVisionError):
    """Configuration is invalid or incompatible with the selected components."""


class RegistrationError(UniversalVisionError):
    """A component registration conflicts with the current registry."""


class UnknownComponentError(UniversalVisionError, KeyError):
    """A named component is not registered."""


class UnsupportedInstructionError(UniversalVisionError):
    """An instruction uses a rule or capability not supported by this installation."""


class InstructionClarificationError(UniversalVisionError):
    """The instruction is incomplete and needs developer clarification."""

    def __init__(self, question: str) -> None:
        self.question = question
        super().__init__(question)


class ProviderConnectionError(UniversalVisionError):
    """The configured local llama.cpp server or model is unavailable."""


class ProviderResponseError(UniversalVisionError):
    """The local inference server returned an invalid or unusable response."""


class InstructionResponseError(UniversalVisionError):
    """Model output did not satisfy the strict compiler response contract."""


class PerceptionError(UniversalVisionError):
    """A perception backend failed while processing caller-provided input."""


class EngineError(UniversalVisionError):
    """The composed vision pipeline could not be configured or run."""


class CallbackDispatchError(UniversalVisionError):
    """One or more registered callbacks failed during event delivery."""

"""Natural-language instruction compiler with strict local response validation."""

import json
from pydantic import ValidationError

from universal_vision.ai.base import LocalJSONProvider
from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.models import (CompilationDisposition, CompilationResult, InstructionDecision,
                                        InstructionResponse, instruction_decision_json_schema)
from universal_vision.ai.prompt import SystemPromptManager
from universal_vision.ai.semantic import (deterministic_unsupported_cue, enforce_explicit_intent, inspect_rule,
                                          requested_output_features, validate_response)
from universal_vision.core.exceptions import (ProviderConnectionError, ProviderResponseError,
                                              UnsupportedInstructionError)
from universal_vision.rules.compiler import compile_rule


class InstructionParser:
    """Compile ordinary language to a validated, capability-checked rule AST."""

    def __init__(self, provider: LocalJSONProvider, capabilities: CapabilityRegistry,
                 prompt_manager: SystemPromptManager | None = None) -> None:
        self.provider = provider
        self.capabilities = capabilities
        self.prompt_manager = prompt_manager or SystemPromptManager()

    def check_connection(self):
        return self.provider.check_connection()

    def parse(self, instruction: str) -> CompilationResult:
        text = instruction.strip()
        if not text:
            error = "Instruction must not be empty"
            return CompilationResult(disposition="error", explanation=error, preflight_error=error)

        cue_error = deterministic_unsupported_cue(text, self.capabilities)
        if cue_error:
            if cue_error.startswith("Please provide"):
                return CompilationResult(disposition="clarification", clarification_question=cue_error,
                                         preflight_error=cue_error)
            return CompilationResult(disposition="unsupported", explanation=cue_error, preflight_error=cue_error)

        try:
            raw = self.provider.generate_json(
                system_prompt=self.prompt_manager.system_prompt,
                user_prompt=self.prompt_manager.user_prompt(text, self.capabilities),
                response_schema=instruction_decision_json_schema(text),
            )
        except (ProviderConnectionError, ProviderResponseError) as exc:
            return CompilationResult(disposition="error", explanation=str(exc), provider_error=str(exc))
        except Exception as exc:
            error = f"Local instruction provider failed: {exc}"
            return CompilationResult(disposition="error", explanation=error, provider_error=error)

        try:
            decoded = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            return CompilationResult(disposition="error", explanation=f"Model response was not strict JSON: {exc}",
                                     raw_response=raw if isinstance(raw, str) else None,
                                     json_decoding_error=str(exc))
        declaration_keys = {"required_entities", "required_modules", "requested_features", "temporal_requirements"}
        if isinstance(decoded, dict) and (declaration_keys & set(decoded)
                or ("unsupported_reason" in decoded and "rule" in decoded)):
            # Preserve the established full response contract for existing providers.
            try:
                response = InstructionResponse.model_validate(decoded)
            except ValidationError as exc:
                return CompilationResult(disposition="error",
                    explanation=f"Model response failed schema validation: {exc}", raw_response=raw,
                    json_valid=True, schema_validation_error=str(exc))
        else:
            try:
                decision = InstructionDecision.model_validate(decoded)
            except ValidationError as exc:
                return CompilationResult(disposition="error",
                    explanation=f"Model response failed schema validation: {exc}", raw_response=raw,
                    json_valid=True, schema_validation_error=str(exc))
            if decision.disposition == CompilationDisposition.CLARIFICATION:
                response = InstructionResponse(disposition=decision.disposition,
                    clarification_question=decision.clarification_question)
            elif decision.disposition == CompilationDisposition.UNSUPPORTED:
                response = InstructionResponse(disposition=decision.disposition,
                    unsupported_reason=decision.unsupported_reason)
            else:
                try:
                    rule = enforce_explicit_intent(decision.rule, text)
                except UnsupportedInstructionError as exc:
                    return self._result(InstructionResponse(disposition=CompilationDisposition.UNSUPPORTED,
                        unsupported_reason=str(exc)), raw, disposition="unsupported", explanation=str(exc),
                        json_valid=True, semantic_validation_error=str(exc))
                report = inspect_rule(rule.condition, rule.subject_type)
                requested_features = report.required_features | requested_output_features(text)
                response = InstructionResponse(
                    disposition=CompilationDisposition.READY,
                    rule=rule,
                    required_entities=tuple(sorted(report.required_entities, key=lambda item: item.value)),
                    required_modules=tuple(sorted({CapabilityRegistry.module_for_feature(name)
                        for name in requested_features}, key=lambda item: item.value)),
                    requested_features=tuple(sorted(requested_features)),
                    temporal_requirements=tuple(sorted(report.temporal_requirements)),
                )
        # Clarification and unsupported answers have no executable rule metadata.
        if response.disposition == CompilationDisposition.CLARIFICATION:
            return self._result(response, raw, disposition="clarification",
                                clarification_question=response.clarification_question, json_valid=True)
        if response.disposition == CompilationDisposition.UNSUPPORTED:
            return self._result(response, raw, disposition="unsupported",
                                explanation=response.unsupported_reason, json_valid=True)
        try:
            validate_response(response, self.capabilities, instruction=text)
        except UnsupportedInstructionError as exc:
            return self._result(response, raw, disposition="unsupported", explanation=str(exc), json_valid=True,
                                semantic_validation_error=str(exc))
        except (ValueError, KeyError) as exc:
            return CompilationResult(disposition="error", explanation=f"Semantic validation failed: {exc}",
                                     raw_response=raw, json_valid=True, semantic_validation_error=str(exc))

        try:
            ast = compile_rule(response.rule)
        except (ValidationError, UnsupportedInstructionError, ValueError, TypeError) as exc:
            return self._result(response, raw, disposition="error",
                                explanation=f"Validated response could not compile to a rule AST: {exc}",
                                json_valid=True, rule_compilation_error=str(exc))
        return self._result(response, raw, disposition="ready", ast=ast, compiled=True, json_valid=True)

    @staticmethod
    def _result(response: InstructionResponse, raw: str, *, disposition: str,
                ast: object | None = None, compiled: bool = False, json_valid: bool = False,
                clarification_question: str | None = None, explanation: str | None = None,
                semantic_validation_error: str | None = None,
                rule_compilation_error: str | None = None) -> CompilationResult:
        return CompilationResult(disposition=disposition, rule_id=response.rule.rule_id if response.rule else None,
                                 required_entities=response.required_entities,
                                 required_modules=response.required_modules,
                                 requested_features=response.requested_features,
                                 temporal_requirements=response.temporal_requirements,
                                 clarification_question=clarification_question, explanation=explanation,
                                 ast=ast, raw_response=raw, json_valid=json_valid, compiled=compiled,
                                 semantic_validation_error=semantic_validation_error,
                                 rule_compilation_error=rule_compilation_error)

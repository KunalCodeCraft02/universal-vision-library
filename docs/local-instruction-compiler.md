# Local instruction compiler

The Phase 4 compiler turns natural language into the existing closed `RuleDefinition` schema, validates it against the enabled capability registry, then invokes the deterministic rule compiler. The model proposes structured data only. No generated code is accepted or executed.

## Local runtime setup

Obtain a SmolLM2-135M-Instruct GGUF Q3_K_M artifact from a source whose provenance and license terms you have reviewed. Place it at:

```text
models/SmolLM2-135M-Instruct-Q3_K_M.gguf
```

The model is deliberately not bundled. Start a local llama.cpp server from the repository root:

```sh
llama-server -m models/SmolLM2-135M-Instruct-Q3_K_M.gguf --host 127.0.0.1 --port 8080
```

UVL defaults to `http://127.0.0.1:8080/v1`, sends requests only to loopback, disables configured HTTP proxies for provider requests, and requires no key. Remote endpoints, credentials, cloud fallback, and external inference providers are not supported. The `/v1` path is a local llama.cpp HTTP interface; UVL does not use an OpenAI hosted API or SDK.

UVL requests structured JSON with llama.cpp's `response_format`. The JSON Schema constrains decoding; llama.cpp does not insert it into the model prompt, so UVL also renders a compact copy in the user prompt. The installed local server reported build `b12919-92f76e5c5`, accepted this response format, and exposed the GGUF's SmolLM chat template (`<|im_start|>` / `<|im_end|>`) with system-role support. The format and schema keyword limits are documented in the [llama.cpp structured-output guide](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md#json-schemas--gbnf).

```python
from universal_vision.ai import CapabilityRegistry, InstructionParser, LocalLLMProvider

provider = LocalLLMProvider()  # default local model path and endpoint
status = provider.check_connection()
if not status.available:
    raise RuntimeError(status.error)

parser = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe())
result = parser.parse("Find visible hands")
```

Use `CapabilityRegistry.from_perception_manager(...)` when a configured manager is available, so validation reflects its enabled backends. `builtin_mediapipe()` only declares the features currently emitted by the initial adapters. In particular, hand gesture/finger classification, eye state, posture classification, and cross-entity interaction recognition are not currently declared. Requests requiring them are explicitly rejected. Region requests need normalized `[x_min, y_min, x_max, y_max]` coordinates.

## Response lifecycle

1. A compact, instruction-specific response schema offers only the legal `ready`, `clarification`, and `unsupported` shapes. The rule-condition schema narrows operator fields and, for simple presence instructions, the only legal entity/operator. A short relevant example and exact enabled capability names accompany the developer instruction.
2. A strict JSON decode rejects markdown and trailing prose.
3. Pydantic remains authoritative and rejects extra fields and invalid condition/disposition combinations. JSON Schema keywords that llama.cpp does not implement, such as `uniqueItems` and schema conditionals, are not relied on for correctness.
4. The model emits only a disposition and (for `ready`) a `RuleDefinition`. UVL derives feature, entity, module, and temporal declarations from that AST plus explicit requested outputs such as landmarks or tracking. Capability and semantic validation still reject unavailable features. Existing full `InstructionResponse` providers remain supported.
5. Deterministic preflight checks reject recognized unavailable gesture, eye-state, posture, and interaction semantics before inference. Region/zone/area entry without normalized coordinates returns clarification. Other instructions use the local model.
6. Only a validated `ready` response is passed to `compile_rule`.

The result distinguishes `ready`, `clarification`, `unsupported`, and `error`. A model response is never trusted just because constrained JSON decoding succeeded.

## Evaluation

`data/instruction_eval.jsonl` is a versioned 100-item test set covering hands, face, body, objects, region entry, unsupported relationships, and temporal sequences. Generate it with `python scripts/generate_instruction_dataset.py`. Run the local model evaluation with:

```sh
python scripts/evaluate_instruction_compiler.py
```

The script reports model-response JSON validity, semantic interpretation accuracy, unsupported instruction precision/recall, module selection accuracy, and rule compilation success with explicit numerators and denominators. It emits null metrics and exits nonzero if the local model or server is unavailable; it does not substitute a mock provider or claim unmeasured accuracy. Dataset labels are a narrow regression benchmark and not a general accuracy guarantee. Unit tests use `MockLLMProvider` and never require a running server.

Each run writes a local per-instruction JSONL diagnostic report to `data/instruction_eval_diagnostics.jsonl` by default (override with `--diagnostics-output`). It records the dataset ID and instruction, expected/actual dispositions, raw model response, JSON/schema/semantic/compile/provider/preflight errors, and generation finish reason/token usage. It contains no image data. `--indices` runs a zero-based comma-separated subset; `--limit` runs the first N records.

`model_response_valid_json_rate` is the sole JSON-validity metric. Its denominator is the number of actual model responses (`model_responses`); deterministic preflight unsupported/clarification decisions are excluded. The report also includes the corresponding numerator under `metric_numerators.model_response_json_valid`. Module-selection accuracy counts every expected-ready instruction in its denominator; an instruction that fails or is rejected is a module-selection miss rather than being silently excluded.

### Historical Phase 4 compiler recovery baseline (before Phase 4.1)

This earlier comparison documents the first compiler recovery from the initial broken response contract. It is not the 86% immediate pre-Phase-4.1 score shown in the separate Phase 4.1 before/after table below. The initial baseline reproduction on the configured model/server was:

| Metric | Baseline | Improved |
|---|---:|---:|
| Model-response valid JSON | 0.5176 (44/85) | 1.00 (60/60) |
| Semantic interpretation accuracy | 0.29 | 0.96 |
| Unsupported precision | 0.4727 | 1.00 |
| Unsupported recall | 0.7429 | 1.00 |
| Module selection accuracy | null (0 ready responses) | 1.00 (60/60) |
| Rule compilation success | 0.0 (0/60 expected-ready) | 1.00 (60/60) |
| Dispositions: ready / clarification / unsupported / error | 0 / 3 / 55 / 42 | 60 / 5 / 35 / 0 |

The baseline sent 85 requests to the model. Of those, 41 ended with `finish_reason="length"` at the old 768-token cap and failed strict JSON decoding; 37 shared `Expecting value: line 192 column 16 (char 4568)`. One more response failed Pydantic validation because `required_modules` contained duplicate values. This accounts for all 42 errors. A representative baseline response for “Detect visible hands” was syntactically valid but declared `requested_features: ["face"]`; semantic capability validation rejected it. Clarification responses were also incorrectly capability-validated despite having no rule.

The improved run uses a 192-token cap, temperature 0, seed 42, and top-p 1.0. All 60 model calls stopped normally and passed strict JSON/Pydantic validation. Forty other instructions were deterministically classified as known unsupported or coordinate clarification before model invocation. The compact decision contract avoids asking the model to echo redundant capability arrays; UVL derives and validates those locally. The constrained schema plus a relevant example improved interpretation, while unsupported preflight rules preserved strict rejection. Phase 4.1 adds deterministic checks that correct sequence order, require `TRACKED_ENTITY_PRESENT` for tracking requests, add explicit object class predicates, retain named entity conditions, and clarify missing or invalid normalized regions.

The Phase 4.1 100-item run used the same SmolLM2-135M-Instruct-Q3_K_M.gguf and llama.cpp build `b12919-92f76e5c5`. Its saved diagnostic report contains 60 ready, 5 clarification, 35 unsupported, and 0 error results. Comparing the 100-item pre-Phase-4.1 report with that saved Phase 4.1 report:

| Metric | Before Phase 4.1 | Phase 4.1 saved run |
|---|---:|---:|
| Model-response valid JSON | 1.00 (60/60) | 1.00 (60/60) |
| Semantic interpretation accuracy | 0.86 (86/100) | 0.96 (96/100) |
| Unsupported precision | 1.00 (35/35) | 1.00 (35/35) |
| Unsupported recall | 1.00 (35/35) | 1.00 (35/35) |
| Module selection accuracy | 0.9667 (58/60) | 1.00 (60/60) |
| Rule compilation success | 1.00 (60/60) | 1.00 (60/60) |
| Errors | 0 | 0 |

Four exact-feature mismatches remain against the checked-in labels: a left/right hand request also requires handedness; “Find the visible body” is labeled as requiring landmarks though it does not ask for them; “Track pose landmarks” is labeled without tracking; and generic objects entering a region is labeled as requiring class classification. These are visible in `data/instruction_eval_diagnostics_phase4_1.jsonl`; the compiler preserves explicit tracking/handedness semantics and does not invent a class filter for generic objects. The 23-case paraphrase-oriented regression set is separate from the 100-item model benchmark: `data/instruction_semantic_regressions.jsonl`, exercised by `tests/test_instruction_semantic_regressions.py`. It checks sequence direction, tracking across entity types and left/right hands, conjunctive/disjunctive object classes, three-entity requests, filtered sequence order and rejection of dropped sequence steps, region clarification, and strict rejection of unavailable features. Those tests use controlled mock responses; they are semantic regression tests, not additional local-model accuracy measurements. The 10-item tuning subset from earlier Phase 4 work is not used as Phase 4.1 evidence.

The archived Phase 4.1 report is a saved run from the developer's local GGUF/server. Re-running model inference requires the unbundled GGUF and a running local llama.cpp server; the source archive does not contain the model artifact. A fresh live-model rerun was therefore not performed in this workspace.

For a deterministic offline re-check of the saved model outputs, run:

```sh
python scripts/replay_instruction_compiler_diagnostics.py
```

This script validates that the archived raw responses align with the 100-item dataset, then reprocesses the 60 saved model responses through the current parser using a mock response provider. It makes no LLM calls and must not be reported as a fresh benchmark. The final replay produced 60/60 valid model-response JSON results, 96/100 semantic matches, 35/35 unsupported precision and recall, 60/60 module selections, 60/60 successful compilations, and zero errors. The replayed per-item records are saved in `data/instruction_eval_diagnostics_phase4_1_replayed.jsonl`. The additional multi-entity/class-combination hardening is also covered by the separate 23-case deterministic regression set and full pytest suite.

## Model and runtime licensing

The [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) identifies the upstream model's license. A third-party GGUF quantization is a separate artifact: verify its original publisher, conversion/quantization provenance, included notices, and redistribution terms before downloading or distributing it. llama.cpp is MIT-licensed ([upstream license](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)). UVL bundles neither artifact.

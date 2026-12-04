"""Measure the configured local instruction compiler against the checked-in dataset."""

import json
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.parser import InstructionParser
from universal_vision.ai.provider import LocalLLMProvider, LocalModelConfig


def _ratio(numerator: int, denominator: int):
    return round(numerator / denominator, 4) if denominator else None


def _calculate_metrics(results):
    """Calculate metrics with explicit, stable denominators for every stage."""
    model_responses = sum(result.raw_response is not None for _, result in results)
    model_json_valid = sum(result.json_valid for _, result in results if result.raw_response is not None)

    def semantic_match(row, result):
        if result.disposition != row["expected_disposition"]:
            return False
        if result.disposition == "ready":
            return set(result.requested_features) == set(row["expected_features"])
        return True

    semantic_correct = sum(semantic_match(row, result) for row, result in results)
    expected_unsupported = [(row, result) for row, result in results
                           if row["expected_disposition"] == "unsupported"]
    predicted_unsupported = [(row, result) for row, result in results
                             if result.disposition == "unsupported"]
    unsupported_true_positives = sum(result.disposition == "unsupported"
                                     for _, result in expected_unsupported)
    expected_ready = [(row, result) for row, result in results if row["expected_disposition"] == "ready"]

    # Failed/unsupported results for expected-ready items count as module
    # selection misses instead of disappearing from the denominator.
    modules_correct = sum(
        result.disposition == "ready"
        and sorted(module.value for module in result.required_modules) == sorted(row["expected_modules"])
        for row, result in expected_ready
    )
    compiled_ready = sum(result.disposition == "ready" and result.compiled
                         for _, result in expected_ready)
    dispositions = {name: sum(result.disposition == name for _, result in results)
                    for name in ("ready", "clarification", "unsupported", "error")}

    return {
        "disposition_counts": dispositions,
        "metrics": {
            "model_response_valid_json_rate": _ratio(model_json_valid, model_responses),
            "semantic_interpretation_accuracy": _ratio(semantic_correct, len(results)),
            "unsupported_instruction_precision": _ratio(unsupported_true_positives, len(predicted_unsupported)),
            "unsupported_instruction_recall": _ratio(unsupported_true_positives, len(expected_unsupported)),
            "module_selection_accuracy": _ratio(modules_correct, len(expected_ready)),
            "rule_compilation_success_rate": _ratio(compiled_ready, len(expected_ready)),
        },
        "metric_denominators": {
            "all_instructions": len(results),
            "model_responses": model_responses,
            "semantic_instructions": len(results),
            "expected_unsupported": len(expected_unsupported),
            "predicted_unsupported": len(predicted_unsupported),
            "module_scored": len(expected_ready),
            "expected_ready": len(expected_ready),
        },
        "metric_numerators": {
            "model_response_json_valid": model_json_valid,
            "semantic_interpretations_correct": semantic_correct,
            "unsupported_true_positives": unsupported_true_positives,
            "module_selections_correct": modules_correct,
            "expected_ready_rules_compiled": compiled_ready,
        },
    }


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--limit", type=int, help="Evaluate only the first N dataset records")
    cli.add_argument("--indices", help="Comma-separated zero-based dataset indices")
    cli.add_argument("--diagnostics-output", type=Path,
                     default=ROOT / "data" / "instruction_eval_diagnostics.jsonl",
                     help="Local JSONL path for per-instruction diagnostics")
    args = cli.parse_args()
    dataset_path = ROOT / "data" / "instruction_eval.jsonl"
    dataset_rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.indices:
        indices = [int(item.strip()) for item in args.indices.split(",") if item.strip()]
        if any(index < 0 or index >= len(dataset_rows) for index in indices):
            cli.error(f"indices must be between 0 and {len(dataset_rows) - 1}")
        rows = [(index, dataset_rows[index]) for index in indices]
    elif args.limit is not None:
        if args.limit < 1:
            cli.error("--limit must be positive")
        rows = list(enumerate(dataset_rows[:args.limit]))
    else:
        rows = list(enumerate(dataset_rows))
    provider = LocalLLMProvider(LocalModelConfig())
    status = provider.check_connection()
    if not status.available:
        print(json.dumps({
            "available": False,
            "endpoint": status.endpoint,
            "model_path": str(provider.config.model_path),
            "model_file_exists": provider.config.model_path.is_file(),
            "dataset_size": len(dataset_rows),
            "error": status.error,
            "metrics": {
                "model_response_valid_json_rate": None,
                "semantic_interpretation_accuracy": None,
                "unsupported_instruction_precision": None,
                "unsupported_instruction_recall": None,
                "module_selection_accuracy": None,
                "rule_compilation_success_rate": None,
            },
        }, indent=2))
        return 2

    parser = InstructionParser(provider, CapabilityRegistry.builtin_mediapipe())
    try:
        server_info = provider.server_info()
    except Exception as exc:
        server_info = {"unavailable": str(exc)}
    results = []
    diagnostics = []
    for index, row in rows:
        result = parser.parse(row["instruction"])
        results.append((row, result))
        diagnostics.append({
            "instruction_id": str(row.get("id", f"eval-{index:03d}")),
            "instruction": row["instruction"],
            "expected_disposition": row["expected_disposition"],
            "expected_features": row.get("expected_features", []),
            "expected_modules": row.get("expected_modules", []),
            "actual_disposition": result.disposition,
            "actual_rule_id": result.rule_id,
            "actual_features": list(result.requested_features),
            "actual_modules": [item.value for item in result.required_modules],
            "actual_entities": [item.value for item in result.required_entities],
            "actual_temporal_requirements": list(result.temporal_requirements),
            "compiled": result.compiled,
            "raw_model_response": result.raw_response,
            "json_decoding_error": result.json_decoding_error,
            "schema_validation_error": result.schema_validation_error,
            "semantic_validation_error": result.semantic_validation_error,
            "rule_compilation_error": result.rule_compilation_error,
            "provider_error": result.provider_error,
            "preflight_error": result.preflight_error,
            "generation_metadata": provider.last_generation_metadata if result.raw_response is not None else None,
            "explanation": result.explanation,
            "json_valid": result.json_valid,
        })
    args.diagnostics_output.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n"
        for item in diagnostics), encoding="utf-8")
    metrics = _calculate_metrics(results)
    report = {
        "available": True,
        "endpoint": status.endpoint,
        "model_id": status.model_id,
        "server_info": server_info,
        "dataset_size": len(dataset_rows),
        "attempted": len(results),
        "diagnostics_jsonl": str(args.diagnostics_output),
        **metrics,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

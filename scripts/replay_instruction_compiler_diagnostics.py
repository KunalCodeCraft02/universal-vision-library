"""Replay archived local-model responses through the current UVL compiler offline.

This validates the current deterministic parser/semantic pipeline against saved
raw model outputs. It does not run inference or measure a fresh model response.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from universal_vision.ai.capabilities import CapabilityRegistry
from universal_vision.ai.mock import MockLLMProvider
from universal_vision.ai.parser import InstructionParser
from scripts.evaluate_instruction_compiler import _calculate_metrics


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object in {path} at line {line_number}")
        rows.append(value)
    return rows


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=ROOT / "data" / "instruction_eval.jsonl")
    cli.add_argument("--input", type=Path,
                     default=ROOT / "data" / "instruction_eval_diagnostics_phase4_1.jsonl",
                     help="Saved diagnostics containing raw_model_response")
    cli.add_argument("--output", type=Path,
                     default=ROOT / "data" / "instruction_eval_diagnostics_phase4_1_replayed.jsonl")
    args = cli.parse_args()

    try:
        dataset = _read_jsonl(args.dataset)
        archived = _read_jsonl(args.input)
        if len(dataset) != len(archived):
            raise ValueError(f"Dataset has {len(dataset)} rows but diagnostics has {len(archived)} rows")

        parser_capabilities = CapabilityRegistry.builtin_mediapipe()
        results = []
        diagnostics = []
        model_responses_replayed = 0
        for index, (row, saved) in enumerate(zip(dataset, archived)):
            instruction = row.get("instruction")
            if not isinstance(instruction, str) or instruction != saved.get("instruction"):
                raise ValueError(f"Dataset/diagnostics instruction mismatch at row {index}")
            raw = saved.get("raw_model_response")
            provider = MockLLMProvider([raw] if raw is not None else [])
            result = InstructionParser(provider, parser_capabilities).parse(instruction)
            if raw is None and provider.requests:
                raise RuntimeError(f"Row {index} required a model response but none was archived")
            if raw is not None:
                model_responses_replayed += 1
                if len(provider.requests) != 1:
                    raise RuntimeError(f"Row {index} did not consume exactly one archived model response")
            results.append((row, result))
            diagnostics.append({
                "instruction_id": str(row.get("id", f"eval-{index:03d}")),
                "instruction": instruction,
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
                "raw_model_response": raw,
                "raw_model_response_replayed": raw is not None,
                "json_valid": result.json_valid,
                "json_decoding_error": result.json_decoding_error,
                "schema_validation_error": result.schema_validation_error,
                "semantic_validation_error": result.semantic_validation_error,
                "rule_compilation_error": result.rule_compilation_error,
                "preflight_error": result.preflight_error,
                "explanation": result.explanation,
            })

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n"
                                                for item in diagnostics), encoding="utf-8")
        report = {
            "mode": "offline replay of archived raw model responses; no fresh inference",
            "dataset_size": len(dataset),
            "model_responses_replayed": model_responses_replayed,
            "diagnostics_jsonl": str(args.output),
            **_calculate_metrics(results),
        }
        print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(json.dumps({"available": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

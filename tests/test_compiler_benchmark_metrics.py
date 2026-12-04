"""Guard benchmark metric scopes and denominators against regression."""

from types import SimpleNamespace

from scripts.evaluate_instruction_compiler import _calculate_metrics


def _result(disposition, *, raw_response=None, json_valid=False, compiled=False, modules=(), features=()):
    return SimpleNamespace(
        disposition=disposition,
        raw_response=raw_response,
        json_valid=json_valid,
        compiled=compiled,
        required_modules=tuple(SimpleNamespace(value=value) for value in modules),
        requested_features=tuple(features),
    )


def test_json_validity_excludes_preflight_decisions_and_has_one_explicit_name():
    rows_and_results = [
        ({"expected_disposition": "ready", "expected_features": ["hands.entities"],
          "expected_modules": ["hands"]},
         _result("ready", raw_response='{"disposition":"ready"}', json_valid=True,
                 compiled=True, modules=["hands"], features=["hands.entities"])),
        ({"expected_disposition": "unsupported", "expected_features": [], "expected_modules": []},
         _result("unsupported", raw_response=None, json_valid=False)),
        ({"expected_disposition": "clarification", "expected_features": [], "expected_modules": []},
         _result("clarification", raw_response=None, json_valid=False)),
    ]

    report = _calculate_metrics(rows_and_results)

    assert report["metrics"]["model_response_valid_json_rate"] == 1.0
    assert "valid_json_rate" not in report["metrics"]
    assert report["metric_denominators"]["model_responses"] == 1
    assert report["metric_numerators"]["model_response_json_valid"] == 1
    assert report["metrics"]["semantic_interpretation_accuracy"] == 1.0


def test_expected_ready_failures_remain_in_module_and_compile_denominators():
    rows_and_results = [
        ({"expected_disposition": "ready", "expected_features": ["hands.entities"],
          "expected_modules": ["hands"]},
         _result("unsupported", raw_response='{"disposition":"unsupported"}', json_valid=True)),
        ({"expected_disposition": "unsupported", "expected_features": [], "expected_modules": []},
         _result("unsupported", raw_response=None, json_valid=False)),
    ]

    report = _calculate_metrics(rows_and_results)

    assert report["metric_denominators"]["module_scored"] == 1
    assert report["metric_numerators"]["module_selections_correct"] == 0
    assert report["metrics"]["module_selection_accuracy"] == 0.0
    assert report["metric_denominators"]["expected_ready"] == 1
    assert report["metrics"]["rule_compilation_success_rate"] == 0.0
    assert report["metrics"]["unsupported_instruction_precision"] == 0.5
    assert report["metrics"]["unsupported_instruction_recall"] == 1.0

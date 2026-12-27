"""Import paths used by AgenticTSA, captured from its source and tests."""

# License: BSD-3-Clause

import json
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import pytest

EXTERNAL_IMPORTS = (
    ("pypots.anomaly_detection.backtest", "ExternalCandidate"),
    ("pypots.anomaly_detection.backtest", "render_report"),
    ("pypots.anomaly_detection.backtest", "commit_selection"),
    ("pypots.anomaly_detection.backtest", "recover_selection"),
    ("pypots.anomaly_detection.backtest", "select"),
    ("pypots.anomaly_detection.backtest", "test_run"),
    ("pypots.anomaly_detection.backtest", "validate_candidates"),
    ("pypots.anomaly_detection.backtest", "validate_bootstrap"),
    ("pypots.cli.backtest", "backtest"),
    ("pypots.cli.pypots_cli", "cli"),
    ("pypots.cli.pypots_cli", "main"),
    ("pypots.forecasting.backtest", "SCORED_BASELINES"),
    ("pypots.forecasting.backtest", "baseline_predictions"),
    ("pypots.forecasting.backtest", "build_candidate"),
    ("pypots.forecasting.backtest", "training_device"),
    ("pypots.forecasting.backtest", "run_lock"),
    ("pypots.forecasting.backtest", "commit_selection"),
    ("pypots.forecasting.backtest", "recover_selection"),
    ("pypots.forecasting.backtest", "select"),
    ("pypots.forecasting.backtest", "inspect_test_state"),
    ("pypots.forecasting.backtest", "recover_test"),
    ("pypots.forecasting.backtest", "test_result"),
    ("pypots.forecasting.backtest", "test_state"),
    ("pypots.forecasting.backtest", "test_run"),
    ("pypots.forecasting.backtest", "validate_bootstrap"),
    ("pypots.forecasting.backtest", "plan_bootstrap"),
    ("pypots.forecasting.backtest", "validate_candidates"),
    ("pypots.forecasting.backtest", "verify_run"),
    ("pypots.imputation.backtest", "FittedCandidate"),
    ("pypots.imputation.backtest", "baseline_predictions"),
    ("pypots.imputation.backtest", "build_model"),
    ("pypots.imputation.backtest", "build_positions"),
    ("pypots.imputation.backtest", "causal_baseline_predictions"),
    ("pypots.imputation.backtest", "model_class"),
    ("pypots.imputation.backtest", "predict_fitted_queries"),
    ("pypots.imputation.backtest", "render_report"),
    ("pypots.imputation.backtest", "commit_selection"),
    ("pypots.imputation.backtest", "recover_selection"),
    ("pypots.imputation.backtest", "select"),
    ("pypots.imputation.backtest", "test_run"),
    ("pypots.imputation.backtest", "verify_run"),
    ("pypots.imputation.backtest", "validate_candidates"),
    ("pypots.imputation.backtest", "validate_bootstrap"),
    ("pypots.model_registry", "get_model_class"),
    ("pypots.sample_backtest", "IneligibleSampleCandidate"),
    ("pypots.sample_backtest", "SampleCandidate"),
    ("pypots.sample_backtest", "SamplePrediction"),
    ("pypots.sample_backtest", "render_report"),
    ("pypots.sample_backtest", "commit_selection"),
    ("pypots.sample_backtest", "recover_selection"),
    ("pypots.sample_backtest", "select"),
    ("pypots.sample_backtest", "test_run"),
    ("pypots.sample_backtest", "validate_candidates"),
    ("pypots.sample_backtest", "validate_bootstrap"),
)


@pytest.mark.parametrize(("module", "name"), EXTERNAL_IMPORTS)
def test_external_import(module, name):
    assert getattr(import_module(module), name) is not None


@pytest.mark.parametrize(
    "module",
    sorted({module for module, _ in EXTERNAL_IMPORTS if module.endswith("backtest")} - {"pypots.cli.backtest"}),
)
def test_a_package_lists_only_the_names_on_the_public_page(module):
    page = (Path(__file__).parents[2] / "docs/public_api.rst").read_text()
    own = page.split(f"* ``{module}`` exports")[1].split("\n* ")[0]
    shared = page.split("Each backtest package exports")[1].split("For forecasting,")[0]
    if module == "pypots.forecasting.backtest":
        own += page.split("For forecasting,")[1].split("For imputation,")[0]
    if module == "pypots.imputation.backtest":
        own += page.split("For imputation,")[1].split("\n\n")[0]
    assert [name for name in import_module(module).__all__ if f"``{name}" not in own + shared] == []


def test_validate_bootstrap_uses_planned_origin_spacing():
    from pypots.forecasting.backtest import validate_bootstrap

    plan = {
        "time_basis": "regular_timestamp",
        "sampling": [{"regular_step_seconds": 3600}],
        "parameters": {"window_stride": 2},
    }
    assert validate_bootstrap(plan, replicates=32, block="5h") == 3
    assert validate_bootstrap(plan, replicates=32, block="5") == 5
    with pytest.raises(ValueError, match="--bootstrap"):
        validate_bootstrap(plan, replicates=0, block="5h")
    with pytest.raises(ValueError, match="--block"):
        validate_bootstrap({**plan, "time_basis": "observation_index"}, replicates=32, block="5h")


@pytest.mark.parametrize("interrupted", [False, True])
def test_external_selection_commit(tmp_path, interrupted):
    from pypots.imputation.backtest import commit_selection, recover_selection

    selection = tmp_path / "selection.json"
    manifest = tmp_path / "manifest.json"
    selection.write_text('{"selected_method":"old"}')
    previous = sha256(selection.read_bytes()).hexdigest()
    manifest.write_text(
        json.dumps(
            {
                "version": 2,
                "task": "imputation",
                "selection_status": "completed",
                "test_access": [],
                "active_test": None,
                "artifacts": {"selection.json": previous},
            }
        )
    )
    choice = {"selected_method": "new", "selection_metric": "mae", "tie_rule": "simplest"}
    if interrupted:
        pending = tmp_path / ".workflow-selection.json"
        contents = json.dumps(choice, ensure_ascii=False, indent=2) + "\n"
        pending.write_text(json.dumps({"prior_sha256": previous, "receipt": contents}))
        selection.write_bytes(contents.encode("utf-8"))
        recover_selection(tmp_path)
        assert not pending.exists()
        recover_selection(tmp_path)
    else:
        commit_selection(tmp_path, choice, {"name": "external"}, prior_sha256=previous)
    assert json.loads(selection.read_bytes()) == choice
    assert (
        json.loads(manifest.read_bytes())["artifacts"]["selection.json"] == sha256(selection.read_bytes()).hexdigest()
    )


def test_legacy_backtest_paths_and_registry_remain_importable():
    for old, name, public in (
        ("pypots.anomaly_detection.backtest.run", "ExternalCandidate", "pypots.anomaly_detection.backtest"),
        ("pypots.anomaly_detection.backtest.run", "select", "pypots.anomaly_detection.backtest"),
        ("pypots.anomaly_detection.backtest.run", "test_run", "pypots.anomaly_detection.backtest"),
        ("pypots.anomaly_detection.backtest.views", "render_report", "pypots.anomaly_detection.backtest"),
        ("pypots.cli.utils", "get_model_class", "pypots.model_registry"),
        ("pypots.forecasting.backtest.artifacts", "run_lock", "pypots.forecasting.backtest"),
        ("pypots.forecasting.backtest.baselines", "baseline_predictions", "pypots.forecasting.backtest"),
        ("pypots.forecasting.backtest.candidates", "build_candidate", "pypots.forecasting.backtest"),
        ("pypots.forecasting.backtest.heldout", "test_run", "pypots.forecasting.backtest"),
        ("pypots.forecasting.backtest.selection", "select", "pypots.forecasting.backtest"),
        ("pypots.forecasting.backtest.verification", "verify_run", "pypots.forecasting.backtest"),
        ("pypots.imputation.backtest.candidates", "build_model", "pypots.imputation.backtest"),
        ("pypots.imputation.backtest.candidates", "model_class", "pypots.imputation.backtest"),
        ("pypots.imputation.backtest.run", "FittedCandidate", "pypots.imputation.backtest"),
        ("pypots.imputation.backtest.run", "select", "pypots.imputation.backtest"),
        ("pypots.imputation.backtest.run", "test_run", "pypots.imputation.backtest"),
        ("pypots.imputation.backtest.verification", "verify_run", "pypots.imputation.backtest"),
        ("pypots.imputation.backtest.views", "render_report", "pypots.imputation.backtest"),
        ("pypots.sample_backtest.candidates", "IneligibleSampleCandidate", "pypots.sample_backtest"),
        ("pypots.sample_backtest.candidates", "SamplePrediction", "pypots.sample_backtest"),
        ("pypots.sample_backtest.run", "SampleCandidate", "pypots.sample_backtest"),
        ("pypots.sample_backtest.run", "select", "pypots.sample_backtest"),
        ("pypots.sample_backtest.run", "test_run", "pypots.sample_backtest"),
        ("pypots.sample_backtest.views", "render_report", "pypots.sample_backtest"),
    ):
        assert getattr(import_module(old), name) is getattr(import_module(public), name)

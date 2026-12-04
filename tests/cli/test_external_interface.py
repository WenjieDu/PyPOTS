"""Import paths used by AgenticTSA, captured from its source and tests."""

# License: BSD-3-Clause

from importlib import import_module

import pytest

EXTERNAL_IMPORTS = (
    ("pypots.anomaly_detection.backtest", "ExternalCandidate"),
    ("pypots.anomaly_detection.backtest", "render_report"),
    ("pypots.anomaly_detection.backtest", "select"),
    ("pypots.anomaly_detection.backtest", "test_run"),
    ("pypots.cli.backtest", "backtest"),
    ("pypots.cli.pypots_cli", "cli"),
    ("pypots.cli.pypots_cli", "main"),
    ("pypots.forecasting.backtest", "SCORED_BASELINES"),
    ("pypots.forecasting.backtest", "baseline_predictions"),
    ("pypots.forecasting.backtest", "build_candidate"),
    ("pypots.forecasting.backtest", "run_lock"),
    ("pypots.forecasting.backtest", "select"),
    ("pypots.forecasting.backtest", "recover_test"),
    ("pypots.forecasting.backtest", "test_result"),
    ("pypots.forecasting.backtest", "test_state"),
    ("pypots.forecasting.backtest", "test_run"),
    ("pypots.forecasting.backtest", "validate_bootstrap"),
    ("pypots.forecasting.backtest", "verify_run"),
    ("pypots.imputation.backtest", "FittedCandidate"),
    ("pypots.imputation.backtest", "build_model"),
    ("pypots.imputation.backtest", "model_class"),
    ("pypots.imputation.backtest", "render_report"),
    ("pypots.imputation.backtest", "select"),
    ("pypots.imputation.backtest", "test_run"),
    ("pypots.imputation.backtest", "verify_run"),
    ("pypots.model_registry", "get_model_class"),
    ("pypots.sample_backtest", "IneligibleSampleCandidate"),
    ("pypots.sample_backtest", "SampleCandidate"),
    ("pypots.sample_backtest", "SamplePrediction"),
    ("pypots.sample_backtest", "render_report"),
    ("pypots.sample_backtest", "select"),
    ("pypots.sample_backtest", "test_run"),
)


@pytest.mark.parametrize(("module", "name"), EXTERNAL_IMPORTS)
def test_external_import(module, name):
    assert getattr(import_module(module), name) is not None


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

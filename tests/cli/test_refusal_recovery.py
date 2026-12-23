"""Task-local model choices and recovery for invalid candidate inputs."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.agent_contract import diagnostic
from pypots.cli.pypots_cli import cli
from pypots.cli.workflows.model_registry import filter_model_kwargs
from pypots.model_registry import get_model_class
from pypots.sample_backtest.candidates import model_config, neural_class, validate_candidates


def test_usage():
    result = CliRunner().invoke(cli, ["model", "describe", "--json", "--typo"])
    item = json.loads(result.stdout)["diagnostics"][0]
    assert item["category"] == "USAGE" and not item["requires_approval"]
    assert "pypots-cli model describe --help" in item["fix"]


def test_suggestions_stay_in_task():
    with pytest.raises(ValueError) as caught:
        get_model_class("imputation", "SAIT")
    assert type(caught.value) is ValueError
    item = diagnostic(caught.value)
    assert item["reason"] == "MODEL_NAME_UNKNOWN" and item["fix"]
    assert "Closest names: SAITS" in item["message"] and "classification" not in item["message"]
    with pytest.raises(ValueError) as caught:
        neural_class("classification", "unknown")
    assert diagnostic(caught.value)["reason"] == "MODEL_NAME_UNKNOWN"


@pytest.mark.parametrize("task,name", [("classification", "TS2Vec-LR"), ("clustering", "TS2Vec-KMeans")])
def test_samples_of_one_step_are_told_to_become_windows(task, name):
    with pytest.raises(ValueError) as caught:
        model_config(get_model_class("representation", "TS2Vec"), task, name, np.ones((30, 1, 2)), {}, {}, 1)
    item = diagnostic(caught.value)
    assert item["reason"] == "DATASET_INVALID" and item["requires_approval"], item
    assert "windows" in item["fix"] and "anomaly detection" in item["fix"]


def test_overrides():
    class Model:
        def __init__(self, width):
            self.width = width

    with pytest.raises(ValueError) as caught:
        filter_model_kwargs(Model, {"widht": 2}, strict=True)
    assert "widht" in str(caught.value) and "constructor" in diagnostic(caught.value)["fix"]
    with pytest.raises(ValueError, match="Model has constructor options without a default: width") as caught:
        filter_model_kwargs(Model, {}, strict=True)
    item = diagnostic(caught.value)
    assert item["reason"] == "CONFIGURATION_INVALID" and "model describe" in item["fix"], item
    with pytest.raises(ValueError) as caught:
        validate_candidates(None, {}, [], configs={"baseline": {}})
    assert "no overrides" in diagnostic(caught.value)["fix"]


def test_no_predictions(tmp_path):
    from ai4ts.evaluation.sample_data import create_plan

    from pypots.sample_backtest import select

    source, plan = tmp_path / "input.json", tmp_path / "plan.json"
    np.save(tmp_path / "values.npy", np.ones((30, 4, 1)))
    source.write_text(json.dumps({"values": "values.npy"}))
    plan.write_text(json.dumps(create_plan(source, "clustering", n_clusters=2)))
    with pytest.raises(ValueError) as caught:
        select(source, plan, tmp_path / "run", task="clustering", candidates=["unknown"])
    item = diagnostic(caught.value)
    assert item["reason"] == "VALIDATION_PREDICTIONS_MISSING" and "unknown" in item["message"]
    assert "--candidates" in item["fix"] and "complete data" in item["fix"]

"""Task-local model choices and recovery for invalid candidate inputs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner

from pypots.anomaly_detection.backtest import candidates as detectors
from pypots.anomaly_detection.backtest.candidates import _candidate_settings, _config
from pypots.cli.agent_contract import diagnostic
from pypots.cli.pypots_cli import cli
from pypots.cli.workflows.model_registry import filter_model_kwargs
from pypots.forecasting.backtest import candidates as forecasters
from pypots.forecasting.backtest.candidates import _candidate_model_class, training_device
from pypots.imputation.backtest.candidates import candidate_config, model_class
from pypots.model_registry import SUPPORTED_TASKS, get_model_class, list_available_models
from pypots.sample_backtest.candidates import model_config, neural_class, validate_candidates
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced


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


@pytest.mark.parametrize("task", SUPPORTED_TASKS)
def test_other_spelling_names_the_model(task):
    with pytest.raises(ValueError, match="not found in task"):
        get_model_class(task, "__class__")
    for name in list_available_models(task)[task]:
        assert get_model_class(task, name).__name__ == name
        if name == name.lower():
            continue
        with pytest.raises(ValueError) as caught:
            get_model_class(task, name.lower())
        item = diagnostic(caught.value)
        assert item["reason"] == "MODEL_NAME_UNKNOWN"
        assert name in item["message"].split("Closest names: ")[1].split(". Available")[0].split(", ")


@pytest.mark.parametrize(
    "choose,name",
    [
        (model_class, "Median"),
        (model_class, "CSDI"),
        (_candidate_model_class, "CSDI"),
        (_candidate_model_class, "LIFTS"),
        (lambda name: neural_class("classification", name), "TS2Vec"),
        (lambda name: _candidate_settings(name, {}), "SplineDetector"),
    ],
)
def test_a_model_that_cannot_compete_is_named_with_its_reason(monkeypatch, choose, name):
    """An agent that asked for Median once read "fit-free method", with neither the name nor a way on."""
    monkeypatch.setattr(detectors, "get_model_class", lambda task, name: object)
    with pytest.raises(ValueError, match=f"^{name} ") as caught:
        choose(name)
    assert_produced(diagnostic(caught.value), REGISTRY, "CANDIDATE_UNSUPPORTED", "choose", details={"model": name})


def test_an_impossible_device_or_epoch_number_states_its_fix(monkeypatch):
    with pytest.raises(ValueError, match="Use --device cpu") as caught:
        training_device("gpu0")
    assert_produced(diagnostic(caught.value), REGISTRY, "TRAINING_DECLARATION_INVALID", "device")
    monkeypatch.setattr(forecasters, "check_device_availability", lambda device_type: None)
    monkeypatch.setattr(forecasters, "device_module", lambda device_type: SimpleNamespace(device_count=lambda: 1))
    with pytest.raises(ValueError, match="No such device cuda:3") as caught:
        training_device("cuda:3")
    assert_produced(diagnostic(caught.value), REGISTRY, "TRAINING_DEVICE_MISSING", "choose")
    plan = {"classes": ["a", "b"], "n_clusters": None}
    for epochs in (0, 2.5, "2", None):
        with pytest.raises(ValueError, match="epochs of SAITS") as caught:
            model_config(
                get_model_class("classification", "SAITS"),
                "classification",
                "SAITS",
                np.ones((30, 4, 2)),
                plan,
                {"epochs": epochs},
                1,
            )
        assert_produced(diagnostic(caught.value), REGISTRY, "TRAINING_DECLARATION_INVALID", "correct")
        for config, task in ((candidate_config, "imputation"), (_config, "anomaly_detection")):
            with pytest.raises(ValueError, match="epochs of SAITS"):
                config("SAITS", get_model_class(task, "SAITS"), np.ones((30, 4, 2)), {"epochs": epochs}, 1)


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


@pytest.mark.parametrize(
    "command,update,field",
    [
        ("train", {"training": {"optimizer": {"name": "adam"}}}, "training.optimizer.name"),
        ("train", {"training": {"optimizer": {"learning_rate": 0.1}}}, "training.optimizer"),
        ("train", {"training": {"optimizer": "Adam"}}, "training.optimizer"),
        ("train", {"task": "IMPUTATION"}, "task"),
        ("train", {"task": None}, "task"),
        ("train", {"model": {}}, "model.name"),
        ("train", {"model": {"name": "Mean"}, "data": {}}, "data.train_set"),
        ("train", {}, "model"),
        ("predict", {"task": "IMPUTATION"}, "task"),
        ("predict", {"task": None}, "task"),
        ("predict", {"model": {}}, "model.name"),
        ("predict", {}, "model"),
        ("benchmark", {"task": "IMPUTATION"}, "task"),
        ("benchmark", {"models": [{"name": "Mean"}], "metrics": ["foo"]}, "metrics"),
        ("benchmark", {}, "models[0].params"),
        ("evaluate", {"metrics": "MAE"}, "--metrics"),
        ("hpo", {"task": "IMPUTATION"}, "task"),
        ("hpo", {"task": None}, "task"),
        ("hpo", {"model": {}}, "model.name"),
        ("hpo", {"search_space": None}, "search_space"),
        ("hpo", {"data": {}}, "data.train_set"),
        ("hpo", {}, "data.val_set"),
        ("hpo", {"tuner": {"sampler": "tpe"}}, "tuner.sampler"),
        ("hpo", {"tuner": {"pruner": "median"}}, "tuner.pruner"),
        ("hpo", {"tuner": {"pruner": "PercentilePruner"}}, "tuner.pruner"),
        ("hpo", {"tuner": {"pruner": {"name": "PercentilePruner", "percentile": 101}}}, "tuner.pruner"),
        ("hpo", {"tuner": {"pruner": {"name": "MedianPruner", "unknown": 1}}}, "tuner.pruner"),
        ("hpo", {"training": {"optimizer": {"name": "adam"}}}, "training.optimizer.name"),
        (
            "hpo",
            {
                "training": {"optimizer": {"learning_rate": 0.1}},
                "search_space": {"n_layers": {"type": "categorical", "choices": [1]}},
            },
            "training.optimizer",
        ),
        ("hpo", {}, "model"),
    ],
)
def test_config_option(tmp_path, monkeypatch, command, update, field):
    import h5py

    data = str(tmp_path / "data.h5")
    with h5py.File(data, "w") as f:
        f["X_ori"] = np.ones((2, 3, 1))
        f["X"] = f["X_ori"][:]
        f["X"][0, 0, 0] = np.nan
    cfg = {"task": "imputation", "model": {"name": "SAITS"}, "data": {"train_set": data, "val_set": data}}
    path = tmp_path / "config.json"
    args = ["--config", str(path)]
    if command == "benchmark":
        cfg["models"] = [cfg.pop("model")]
        cfg["data"]["test_set"] = data
    elif command == "predict":
        monkeypatch.setattr("pypots.cli.workflows.prediction.check_model", lambda *args: None)
        args += ["--model_path", data, "--test_set", data]
    elif command == "evaluate":
        args = ["--predictions", data, "--ground_truth", data, "--task", "imputation", "--metrics", update["metrics"]]
    elif command == "hpo":
        pytest.importorskip("optuna")
        cfg["search_space"] = {"lr": {"type": "categorical", "choices": [0.1]}}
        args += ["--n_trials", "1"]
        if field == "data.val_set":
            del cfg["data"]["val_set"]
    path.write_text(json.dumps({k: v for k, v in {**cfg, **update}.items() if v is not None}))
    result = CliRunner().invoke(cli, [command, *args, "--json"])
    item = json.loads(result.stdout)["diagnostics"][0]
    assert result.exit_code and item.get("reason") == "CONFIGURATION_INVALID" and item.get("fix"), item
    assert item["details"]["field"] == field
    if field in ("model", "models[0].params"):
        assert "n_steps" in item["message"]
    if "PercentilePruner" in str(update):
        assert "percentile" in item["message"]

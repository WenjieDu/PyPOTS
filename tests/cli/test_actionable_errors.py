"""Assert the CLI recovery actions are usable and preserve input roles."""

import json
import re
import shlex

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child


@pytest.mark.parametrize(
    ("args", "remedy"),
    [
        (["data", "split", "--train_ratio", "0.2"], "--train_ratio 0.7 --val_ratio 0.1 --test_ratio 0.2"),
        (
            ["data", "load", "--dataset", "physionet_2012", "--preprocessing", "standard-v1"],
            "--dataset beijing_air_quality --pattern point --rate 0.1",
        ),
        (["data", "load", "--dataset", "beijing_air_quality", "--preprocessing", "standard-v1"], "Set --output_dir"),
        (["model", "profile", "--task", "bogus", "--json"], "is not one of 'imputation'"),
        (
            ["model", "describe", "--task", "forecasting", "--name", "Bogus", "--json"],
            "pypots-cli model list --task forecasting",
        ),
    ],
)
def test_command_validation_remedies(tmp_path, args, remedy):
    if args[:2] == ["data", "split"]:
        source = tmp_path / "source.h5"
        source.touch()
        args += ["--input", str(source)]
    if args[0] == "data":
        args += ["--output_dir", str(tmp_path)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0
    assert remedy in result.output
    if remedy == "Set --output_dir":
        # Existing occupied benchmark destination is the approved P-1253 exit change.
        from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced, fix_reference_problems

        assert result.exit_code == 1
        machine = CliRunner().invoke(cli, [*args, "--json"])
        assert machine.exit_code == 1, machine.output
        document = json.loads(machine.stdout)
        assert_produced(document, REGISTRY, "OUTPUT_OCCUPIED", "rerun")
        assert not fix_reference_problems(document, {"pypots-cli": cli})


@pytest.mark.parametrize("command", ["train", "predict"])
def test_user_model_conflict_command(tmp_path, command):
    path = tmp_path / "file.json"
    path.write_text("{}")
    args = ["--config", str(path)] if command == "train" else ["--model_path", str(path), "--test_set", str(path)]
    result = CliRunner().invoke(cli, [command, *args, "--model-class", "module:Class", "--model", "SAITS"])
    assert result.exit_code == 2
    assert "drop --model and --model-spec and remove model.name from --config" in result.output


@pytest.mark.parametrize(
    ("damage", "remedy"),
    [
        ("split", "set --data to train.h5 from pypots-cli data prepare"),
        ("windows", "X and X_pred must have the same number of windows"),
        ("mask", "invalid X_pred_valid_mask"),
        ("horizon", "task state does not match X_pred"),
        ("targets", "target_features do not match X_pred"),
    ],
)
def test_recommend_recovers_prepared_training_roles(tmp_path, damage, remedy):
    source = tmp_path / "train.h5"
    with h5py.File(source, "w") as handle:
        handle["X"] = np.zeros((2, 4, 2))
        handle["X_pred"] = np.zeros((1 if damage == "windows" else 2, 2, 1))
        if damage == "split":
            handle.attrs["split_role"] = "test"
        elif damage == "mask":
            handle["X_pred_valid_mask"] = np.zeros((2, 2, 2))
        elif damage == "horizon":
            handle.attrs["task_state"] = json.dumps({"n_pred_steps": 5})
        elif damage == "targets":
            handle.attrs["task_state"] = json.dumps({"target_features": ["a", "b"]})
    result = CliRunner().invoke(
        cli,
        [
            "recommend",
            "--task",
            "forecasting",
            "--data",
            str(source),
            "--models",
            "DLinear",
            "--output_dir",
            str(tmp_path / "configs"),
        ],
    )
    assert result.exit_code == 1
    assert remedy in result.output
    assert "pypots-cli data prepare" in result.output


def test_candidate_and_tuning_remedies():
    from pypots.cli.utils import filter_model_kwargs, resolve_criterion_params
    from pypots.forecasting.backtest.candidates import IneligibleCandidate, _check_probe_shape, build_candidate
    from pypots.forecasting.dlinear import DLinear
    from pypots.hpo import _create_sampler as create_sampler

    with pytest.raises(IneligibleCandidate, match="--targets_only only"):
        _check_probe_shape(np.zeros((2, 2, 3)), (2, 2, 1), 3)
    with pytest.raises(IneligibleCandidate, match="Use DLinear"):
        build_candidate("CSDI", {}, {}, "cpu", 1)
    with pytest.raises(ValueError, match="set n_steps to 4"):
        data = {"X": np.zeros((2, 4, 1)), "X_pred": np.zeros((2, 2, 1))}
        build_candidate("DLinear", {"model": {"n_steps": 6}, "training": {}}, data, "cpu", 1)
    with pytest.raises(ValueError, match="Set training_loss to MAE or MSE"):
        resolve_criterion_params({"training_loss": "bogus"})
    with pytest.raises(ValueError, match="Remove these keys from the model or training configuration"):
        filter_model_kwargs(DLinear, {"bogus": 1}, strict=True)
    with pytest.raises(ValueError, match=re.escape("Set search_space.lr.type to categorical")):
        create_sampler("Grid", {"lr": {"type": "float"}})


def test_scoring_remedies_require_the_bound_inputs():
    from pypots.cli.evaluate import (
        evaluate_classification,
        evaluate_clustering,
        evaluate_forecasting,
        imputation_scoring_mask,
    )

    with pytest.raises(ValueError, match="forecasting H5 used as --test_set"):
        evaluate_forecasting({}, {}, ["mae"])
    with pytest.raises(ValueError, match="prepared held-out imputation H5 as --ground_truth"):
        imputation_scoring_mask({"X": np.ones((1, 2, 1)), "X_ori": np.ones((1, 2, 1))})
    with pytest.raises(ValueError, match="--predictions to an H5 with classification_proba"):
        evaluate_classification({"classification": np.array([0, 1])}, {"y": np.array([0, 1])}, ["roc_auc"])
    with pytest.raises(ValueError, match="--predictions to an H5 with one finite z vector"):
        evaluate_clustering({"clustering": np.array([0, 1])}, {}, ["silhouette"])


def test_data_plan_flag_and_array_copy(tmp_path, monkeypatch):
    import ai4ts.data_protocols.preparation.ingestion_plans as ingestion
    from ai4ts.data_protocols.contracts.fingerprints import content_sha256

    plan = tmp_path / "plan.json"
    content = {"version": 1, "request": {"task": "forecasting"}}
    plan.write_text(json.dumps({**content, "sha256": content_sha256(content)}))
    source = tmp_path / "source.csv"
    source.touch()
    monkeypatch.setattr(ingestion, "validate_ingestion_plan", lambda *args: None)
    runner = CliRunner()
    args = [
        "data",
        "prepare",
        "--plan",
        str(plan),
        "--task",
        "imputation",
        "--input",
        str(source),
        "--output",
        str(tmp_path / "out.h5"),
        "--set_type",
        "train",
    ]
    conflict = runner.invoke(cli, args)
    assert conflict.exit_code == 1
    assert "Drop --task or set --task forecasting" in conflict.output
    machine = runner.invoke(cli, [*args, "--json"])
    assert machine.exit_code == 1, machine.output
    entry = load_child(machine.stdout)["diagnostics"][0]
    assert entry["category"] == "STATE" and entry["reason"] == "PLAN_OVERRIDE_MISMATCH"
    assert not (tmp_path / "out.h5").exists()

    source = tmp_path / "array with spaces.npy"
    source.touch()
    output = tmp_path / "out.npy"
    result = runner.invoke(cli, ["data", "convert", "--input", str(source), "--output", str(output)])
    assert result.exit_code == 2
    assert shlex.join(["cp", "-n", str(source), str(output)]) in result.output
    assert not output.exists()


def test_prediction_file_remedies(tmp_path):
    from pypots.data.saving.h5 import save_bound_predictions, validate_bound_predictions

    source = tmp_path / "input.h5"
    output = tmp_path / "predictions.h5"
    x = np.ones((1, 2, 1))
    with h5py.File(source, "w") as handle:
        handle["X"] = x
    with pytest.raises(ValueError, match="Set --output to a separate H5 file"):
        save_bound_predictions({"imputation": x}, output_path=str(source), input_path=str(source))
    save_bound_predictions({"imputation": x}, output_path=str(output), input_path=str(source))
    with h5py.File(output, "a") as handle:
        handle.attrs["input_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Set --ground_truth to the exact H5 used for prediction"):
        validate_bound_predictions(str(output), str(source))


@pytest.mark.parametrize(
    ("manifest", "remedy"),
    [
        ({"version": 1}, "Run backtest select with a new --output_dir"),
        ({"version": 2, "selection_status": "incomplete"}, "Repeat the original backtest select command with --resume"),
    ],
)
def test_incomplete_receipt_remedies(tmp_path, manifest, remedy):
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    result = CliRunner().invoke(cli, ["backtest", "show", "--run", str(tmp_path)])
    assert result.exit_code == 1
    assert remedy in result.output


def test_invalid_checkpoint_names_the_cli_option(tmp_path, monkeypatch):

    checkpoint = tmp_path / "corrupt.pypots"
    checkpoint.touch()
    result = CliRunner().invoke(cli, ["model", "inspect", "--path", str(checkpoint)])
    assert result.exit_code == 1
    assert f"Cannot read model file '{checkpoint}'" in result.output
    result = CliRunner().invoke(cli, ["model", "inspect", "--path", str(checkpoint), "--json"])
    refusal = load_child(result.stdout)["diagnostics"][0]
    assert (refusal["reason"], refusal["category"], refusal["target"]) == (
        "ARTIFACT_PAYLOAD_INVALID",
        "INPUT",
        "--path",
    )


def test_developer_root_and_conda_remedies(tmp_path, monkeypatch):
    from pypots.cli import env
    from pypots.cli.base import check_if_under_root_dir

    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="Change to the PyPOTS root containing pyproject.toml"):
        check_if_under_root_dir()
    monkeypatch.setattr(env, "check_if_under_root_dir", lambda **_: True)
    monkeypatch.setattr(env.shutil, "which", lambda _: None)
    result = CliRunner().invoke(cli, ["env", "--install", "dev", "--tool", "conda"])
    assert result.exit_code != 0 and "Re-run with --tool pip" in str(result.exception)


def test_custom_model_reference_remedies(tmp_path):
    from click import ClickException

    from pypots.cli.utils import load_user_model_class

    with pytest.raises(ClickException, match="Check the source path, imports and syntax"):
        load_user_model_class(f"{tmp_path / 'missing.py'}:Forecast", "forecasting")
    model_path = tmp_path / "wrong.py"
    model_path.write_text("class Forecast: pass\n")
    with pytest.raises(ClickException, match="Set --model-class to an existing subclass for --task forecasting"):
        load_user_model_class(f"{model_path}:Forecast", "forecasting")


def test_unsupported_tuning_key_remedy(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"task": "forecasting", "model": {"name": "DLinear"}, "search_space": {"bogus": {}}}))
    result = CliRunner().invoke(cli, ["hpo", "--config", str(config)])
    assert result.exit_code != 0
    assert "Remove those keys from search_space" in str(result.exception)


@pytest.mark.parametrize(
    ("task", "suffix", "remedy"),
    [
        ("imputation", "h5", "Check that the file is readable HDF5"),
        ("forecasting", "csv", "set --data to prepared forecasting train.h5 or train.hdf5"),
    ],
)
def test_recommend_invalid_file_remedy(tmp_path, task, suffix, remedy):
    source = tmp_path / f"bad.{suffix}"
    source.touch()
    result = CliRunner().invoke(cli, ["recommend", "--task", task, "--data", str(source)])
    assert result.exit_code == (1 if suffix == "h5" else 2) and remedy in result.output

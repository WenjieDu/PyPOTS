"""CLI validation and HDF5 train/predict for composed forecasters."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.utils.tsa_cli_core import load_child


@pytest.fixture
def spec_path(tmp_path):
    spec = {
        "spec_version": 1,
        "task": "forecasting",
        "dims": {"T": 5, "F": 3, "H": 2, "K": 1},
        "stages": [
            {"block": "time_linear", "params": {"out_len": "H"}},
            {"block": "feature_linear", "params": {"d_out": "K"}},
        ],
    }
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def test_compose_validate_and_count(spec_path):
    runner = CliRunner()
    args = ["compose", "validate", str(spec_path)]
    result = runner.invoke(cli, [*args, "--json", "--count-params"])
    assert result.exit_code == 0, result.output
    value = load_child(result.stdout)["data"]
    assert "valid" not in value and value["parameter_count"] == 16
    assert value["stages"][-1]["outputs"] == [{"shape": {"batch": "B", "extents": [2, 1]}}]
    human = runner.invoke(cli, args)
    assert human.exit_code == 0 and "time_linear" in human.output


def test_compose_validate_invalid_spec_and_json(spec_path):
    runner = CliRunner()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["stages"][1]["params"] = {"d_in": 8, "d_out": 1}
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    args = ["compose", "validate", str(spec_path), "--json"]
    result = runner.invoke(cli, args)
    assert result.exit_code == 1
    report = load_child(result.stdout)
    message = report["diagnostics"][0]["message"]
    assert report["data"] == {} and "stage 1" in message and "d_in" in message
    assert "Remove those keys from params" in message
    spec_path.write_text("{broken", encoding="utf-8")
    result = runner.invoke(cli, args)
    assert result.exit_code == 1 and load_child(result.stdout)["data"] == {}


def test_compose_schema_cli():
    result = CliRunner().invoke(cli, ["compose", "schema", "--json"])
    assert result.exit_code == 0, result.output
    from pypots.compose import spec_json_schema

    data = load_child(result.stdout)["data"]
    assert (data["task"], data["spec_version"]) == ("forecasting", 1)
    assert json.loads(data["schema_json"]) == spec_json_schema()


def test_model_spec_cli_h5_train_and_predict(tmp_path, spec_path):
    rng = np.random.default_rng(23)
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as file:
        x = rng.normal(size=(6, 5, 3)).astype(np.float32)
        x[0, 0, 0] = np.nan
        file.create_dataset("X", data=x)
        file.create_dataset("X_pred", data=rng.normal(size=(6, 2, 1)).astype(np.float32))
    runner = CliRunner()
    train = runner.invoke(
        cli,
        [
            "train",
            "--model-spec",
            str(spec_path),
            "--train_set",
            str(path),
            "--val_set",
            str(path),
            "--saving_path",
            str(tmp_path / "runs"),
            "--device",
            "cpu",
            "--epochs",
            "1",
        ],
    )
    assert train.exit_code == 0, (train.output, train.exception)
    (checkpoint,) = (tmp_path / "runs").rglob("ComposedForecaster.pypots")
    output = tmp_path / "predictions.h5"
    args = [
        "predict",
        "--model-spec",
        str(spec_path),
        "--model_path",
        str(checkpoint),
        "--test_set",
        str(path),
        "--device",
        "cpu",
        "--output",
        str(output),
    ]
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    with h5py.File(output, "r") as file:
        forecast = file["forecasting"][:]
    assert forecast.shape == (6, 2, 1) and np.isfinite(forecast).all()

    from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced

    bad = tmp_path / "not-hdf5.h5"
    bad.write_bytes(b"not an HDF5 file")
    bad_args = list(args)
    bad_args[bad_args.index("--test_set") + 1] = str(bad)
    bad_output = tmp_path / "bad_predictions.h5"
    bad_args[bad_args.index("--output") + 1] = str(bad_output)
    for mode in ([], ["--json"]):
        result = runner.invoke(cli, [*bad_args, *mode])
        assert result.exit_code == 1, (result.output, result.exception)
        if mode:
            assert_produced(
                json.loads(result.stdout), REGISTRY, "DATASET_INVALID", "matching_dataset", details={"check": "format"}
            )
    assert not bad_output.exists()

    wrong = json.loads(spec_path.read_text(encoding="utf-8"))
    wrong["dims"]["T"] = 6
    spec_path.write_text(json.dumps(wrong), encoding="utf-8")
    mismatch = runner.invoke(cli, args)
    assert mismatch.exit_code == 1 and "spec" in mismatch.output and "match" in mismatch.output
    assert "Set --model-spec to the spec used to train it" in mismatch.output


def test_train_model_spec_and_named_model_are_exclusive(spec_path):
    result = CliRunner().invoke(cli, ["train", "--model-spec", str(spec_path), "--model", "TEFN"])
    assert result.exit_code == 2 and "--model" in result.output
    assert "drop --model and remove the model section from --config" in result.output

    result = CliRunner().invoke(cli, ["train", "--model-spec", str(spec_path), "--task", "imputation"])
    assert result.exit_code == 1 and "Set --task forecasting" in result.output


def test_train_model_spec_requires_a_log_directory_without_config(tmp_path, spec_path):
    train_set = tmp_path / "train.h5"
    with h5py.File(train_set, "w") as handle:
        handle["X"] = np.ones((2, 5, 3))
        handle["X_pred"] = np.ones((2, 2, 1))
    result = CliRunner().invoke(cli, ["train", "--model-spec", str(spec_path), "--train_set", str(train_set)])
    assert result.exit_code == 2, (result.output, result.exception)
    assert "Provide --saving_path when training without --config" in result.output

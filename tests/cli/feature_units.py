import json

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.data import (
    _prepare_with_pipeline,
    _save_bound_predictions,
    _validate_bound_predictions,
    data_prepare,
    data_reconstruct,
)
from pypots.cli.evaluate import _evaluate_imputation_forecasting, load_imputation_ground_truth
from pypots.utils.logging import logger


@pytest.mark.parametrize("task", ["imputation", "forecasting"])
def test_units_metric_order_numerical_equivalence_and_prediction_binding(tmp_path, task):
    source = tmp_path / "source.csv"
    source.write_text("a,b\n" + "".join(f"{i},{2 * i}\n" for i in range(48)))
    base = {
        "task": task,
        "set_type": "train",
        "missing_rate": 0.25,
        "window_size": 8,
        "seed": 2024,
        "logger": logger,
        "schema_mapping": {"feature_cols": ["a", "b"]},
        "preprocessing": "standard-v1",
    }
    if task == "forecasting":
        base.update(n_pred_steps=2, target_features=["b", "a"])
    old, new = tmp_path / "old.h5", tmp_path / "new.h5"
    _prepare_with_pipeline(source, str(old), **base)
    _prepare_with_pipeline(source, str(new), feature_units={"a": "m", "b": "s"}, **base)
    old_data, new_data = load_imputation_ground_truth(old), load_imputation_ground_truth(new)
    for key in ("X", "X_ori", "valid_mask", "indicating_mask", "X_pred"):
        if key in old_data:
            np.testing.assert_equal(old_data[key], new_data[key])
    assert old_data["scaler_state"] == new_data["scaler_state"]
    truth = new_data["X_ori"] if task == "imputation" else new_data["X_pred"]
    prediction = {task: np.nan_to_num(truth) + 1}
    old_metrics = _evaluate_imputation_forecasting(task, prediction, old_data, ["mae", "mse", "rmse"])
    metrics = _evaluate_imputation_forecasting(task, prediction, new_data, ["mae", "mse", "rmse"])
    for key in ("mae", "mse", "rmse", "raw", "standardized", "scored_positions"):
        assert metrics[key] == old_metrics[key]
    items = metrics["per_feature" if task == "imputation" else "per_target"]
    assert [i["unit"] for i in items] == (["m", "s"] if task == "imputation" else ["s", "m"])
    assert items[0]["metric_units"]["standardized"] == "dimensionless"
    assert items[0]["metric_units"]["raw"]["mse"] == f"({items[0]['unit']})^2"
    assert metrics["raw_aggregate_unit"].startswith("mixed")
    pred_path = tmp_path / "prediction.h5"
    _save_bound_predictions(prediction, pred_path, new)
    _validate_bound_predictions(pred_path, new)
    with h5py.File(pred_path, "a") as file:
        changed = json.loads(file.attrs["feature_semantics"])
        changed["units"]["a"] = "km"
        file.attrs["feature_semantics"] = json.dumps(changed)
    with pytest.raises(ValueError, match="binding"):
        _validate_bound_predictions(pred_path, new)
    if task == "imputation":
        result = CliRunner().invoke(
            data_reconstruct,
            [
                "--predictions",
                str(pred_path),
                "--registry",
                str(tmp_path / "new_registry.json"),
                "--source_csv",
                str(source),
                "--output",
                str(tmp_path / "bad.csv"),
            ],
        )
        assert result.exit_code != 0 and not (tmp_path / "bad.csv").exists()


@pytest.mark.parametrize("damage", ["description", "digest", "source", "order"])
def test_declared_units_fail_closed(tmp_path, damage):
    source = tmp_path / "source.csv"
    source.write_text("a,b\n1,2\n3,4\n5,6\n7,8\n")
    target = tmp_path / "data.h5"
    _prepare_with_pipeline(
        source,
        str(target),
        "imputation",
        "train",
        0.25,
        4,
        2024,
        logger,
        schema_mapping={"feature_cols": ["a", "b"]},
        feature_units={"a": "m"},
    )
    with h5py.File(target, "a") as file:
        binding = json.loads(file.attrs["pypots_binding"])
        if damage == "description":
            del file.attrs["feature_semantics"]
        elif damage == "digest":
            del binding["feature_semantics_sha256"]
        elif damage == "source":
            binding["source_sha256"] = "0" * 64
        else:
            binding["feature_columns"].reverse()
        file.attrs["pypots_binding"] = json.dumps(binding)
    with pytest.raises(ValueError):
        load_imputation_ground_truth(target)


def test_cli_optional_units_and_saved_state(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("a,b\n" + "".join(f"{i},{i * 2}\n" for i in range(24)))
    roles, units = tmp_path / "roles.json", tmp_path / "units.json"
    roles.write_text(json.dumps({"feature_cols": ["a", "b"]}))
    units.write_text(json.dumps({"a": "m"}))
    train = tmp_path / "train.h5"
    options = [
        "--input",
        str(source),
        "--task",
        "imputation",
        "--schema_mapping",
        str(roles),
        "--window_size",
        "8",
        "--require_pipeline",
        "--preprocessing",
        "standard-v1",
    ]
    result = CliRunner().invoke(
        data_prepare, options + ["--output", str(train), "--set_type", "train", "--feature_units", str(units)]
    )
    assert result.exit_code == 0, result.output
    test = tmp_path / "test.h5"
    result = CliRunner().invoke(
        data_prepare,
        options
        + [
            "--output",
            str(test),
            "--set_type",
            "test",
            "--scaler",
            str(tmp_path / "train_scaler.json"),
            "--unit_state",
            str(tmp_path / "train_units.json"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert load_imputation_ground_truth(test)["feature_semantics"]["units"] == {"a": "m", "b": "unknown"}

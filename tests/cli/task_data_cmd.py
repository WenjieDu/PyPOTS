import json

import h5py
import numpy as np
from click.testing import CliRunner

from pypots.cli.data import data
from pypots.cli.evaluate import load_imputation_ground_truth
from pypots.data.saving.h5 import save_bound_predictions, validate_bound_predictions


def test_batch_classification_reuses_training_mapping_and_window(tmp_path):
    train, val = tmp_path / "train.csv", tmp_path / "val.csv"
    train.write_text("SAMPLE_ID,CLAF_TARGET,a\n001,zebra,1\n001,zebra,2\n002,ant,3\n002,ant,4\n")
    val.write_text("SAMPLE_ID,CLAF_TARGET,a\n003,zebra,20\n")
    output = tmp_path / "data"
    result = CliRunner().invoke(
        data,
        [
            "prepare",
            "--train",
            str(train),
            "--val",
            str(val),
            "--output_dir",
            str(output),
            "--task",
            "classification",
            "--preprocessing",
            "standard-v1",
            "--missing_rate",
            "0",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    truth = load_imputation_ground_truth(output / "val.h5")
    assert truth["task_state"]["classes"] == ["ant", "zebra"] and truth["y"].tolist() == [1]
    assert truth["X"].shape == (1, 2, 1) and truth["scaler_state"]["mean"] == [2.5]
    predicted = tmp_path / "pred.h5"
    save_bound_predictions({"classification_proba": np.array([[0.1, 0.9]])}, predicted, output / "val.h5")
    validate_bound_predictions(predicted, output / "val.h5")
    with h5py.File(predicted) as f:
        assert json.loads(f.attrs["task_state"]) == truth["task_state"]


def test_forecast_cli_future_keys_and_state_reuse(tmp_path):
    train, val = tmp_path / "train.csv", tmp_path / "val.csv"
    train.write_text("a,b,c\n" + "\n".join(f"{i},{i * 10},{i * 100}" for i in range(12)))
    val.write_text("a,b,c\n" + "\n".join(f"{i},{i * 10},{i * 100}" for i in range(12, 24)))
    output = tmp_path / "data"
    result = CliRunner().invoke(
        data,
        [
            "prepare",
            "--train",
            str(train),
            "--val",
            str(val),
            "--output_dir",
            str(output),
            "--task",
            "forecasting",
            "--preprocessing",
            "standard-v1",
            "--window_size",
            "4",
            "--n_pred_steps",
            "2",
            "--target_features",
            "c,a",
            "--missing_rate",
            "0",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    truth = load_imputation_ground_truth(output / "val.h5")
    assert truth["X"].shape == (7, 4, 3) and truth["X_pred"].shape == (7, 2, 2)
    assert truth["target_features"] == ["c", "a"] and "indicating_mask" not in truth
    state = output / "train_task_state.json"
    single = tmp_path / "single.h5"
    result = CliRunner().invoke(
        data,
        [
            "prepare",
            "--input",
            str(val),
            "--output",
            str(single),
            "--task",
            "forecasting",
            "--set_type",
            "test",
            "--preprocessing",
            "standard-v1",
            "--task_state",
            str(state),
            "--missing_rate",
            "0",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    np.testing.assert_equal(load_imputation_ground_truth(single)["X_pred"], truth["X_pred"])

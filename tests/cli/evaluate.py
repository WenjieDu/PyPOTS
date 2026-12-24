"""
Test cases for the CLI command `pypots.cli.evaluate`.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.evaluate import evaluate
from pypots.data.saving.h5 import save_dict_into_h5
from tests.cli.config import PROJECT_ROOT_DIR


class TestPyPOTSCLIEvaluate(unittest.TestCase):
    os.chdir(PROJECT_ROOT_DIR)

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(dir=PROJECT_ROOT_DIR)
        n_samples, n_steps, n_features = 50, 6, 5
        np.random.seed(2023)
        predictions = np.random.randn(n_samples, n_steps, n_features)
        ground_truth = np.random.randn(n_samples, n_steps, n_features)
        indicating_mask = np.ones_like(ground_truth)

        self.pred_path = os.path.join(self.temp_dir, "predictions.h5")
        self.gt_path = os.path.join(self.temp_dir, "ground_truth.h5")

        save_dict_into_h5({"imputation": predictions}, self.pred_path)
        save_dict_into_h5({"X_ori": ground_truth, "indicating_mask": indicating_mask}, self.gt_path)

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @pytest.mark.xdist_group(name="cli-evaluate")
    def test_0_evaluate_imputation(self):
        runner = CliRunner()
        result = runner.invoke(
            evaluate,
            [
                "--predictions",
                self.pred_path,
                "--ground_truth",
                self.gt_path,
                "--task",
                "imputation",
                "--metrics",
                "mse,mae",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    @pytest.mark.xdist_group(name="cli-evaluate")
    def test_1_evaluate_with_output(self):
        output_path = os.path.join(self.temp_dir, "eval_results.json")
        runner = CliRunner()
        result = runner.invoke(
            evaluate,
            [
                "--predictions",
                self.pred_path,
                "--ground_truth",
                self.gt_path,
                "--task",
                "imputation",
                "--metrics",
                "mse,mae",
                "--output",
                output_path,
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(output_path)

    @pytest.mark.xdist_group(name="cli-evaluate")
    def test_2_evaluate_anomaly_detection(self):
        # detectors save flattened step-wise predictions, while the labels keep the shape [n_samples, n_steps]
        labels = np.random.randint(0, 2, size=(50, 6))
        pred_path = os.path.join(self.temp_dir, "anomaly_predictions.h5")
        gt_path = os.path.join(self.temp_dir, "anomaly_ground_truth.h5")
        output_path = os.path.join(self.temp_dir, "anomaly_results.json")
        save_dict_into_h5({"anomaly_detection": labels.reshape(-1)}, pred_path)
        save_dict_into_h5({"y": labels}, gt_path)

        result = CliRunner().invoke(
            evaluate,
            [
                "--predictions",
                pred_path,
                "--ground_truth",
                gt_path,
                "--task",
                "anomaly_detection",
                "--output",
                output_path,
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        with open(output_path, encoding="utf-8") as f:
            assert json.load(f)["f1"] == 1.0


def test_imputation_masks_and_entry_consistency(tmp_path):
    from pypots.cli.benchmark import compute_metrics
    from pypots.cli.evaluate import evaluate_imputation_forecasting

    target = np.array([[[1.0], [np.nan], [3.0], [np.nan]]])
    inputs = np.array([[[np.nan], [np.nan], [3.0], [np.nan]]])
    valid = np.array([[[1], [1], [1], [0]]])
    gt = {"X_ori": target, "X": inputs, "valid_mask": valid}
    pred = {"imputation": np.array([[[2.0], [np.nan], [99.0], [np.nan]]])}
    path = tmp_path / "val.h5"
    save_dict_into_h5(gt, str(path))
    metrics = ["mae", "mse", "rmse"]
    expected = dict.fromkeys(metrics, 1.0)
    assert evaluate_imputation_forecasting("imputation", pred, gt, metrics) == expected
    assert compute_metrics("imputation", pred, str(path), metrics) == expected
    for mask in [np.zeros_like(target), np.ones_like(target), np.ones((1, 2, 1)), np.full_like(target, 0.5)]:
        with pytest.raises(ValueError):
            evaluate_imputation_forecasting("imputation", pred, dict(gt, indicating_mask=mask), metrics)
    with pytest.raises(ValueError, match="Non-finite"):
        evaluate_imputation_forecasting("imputation", {"imputation": target * np.nan}, gt, metrics)
    with pytest.raises(ValueError, match="shapes"):
        evaluate_imputation_forecasting("imputation", {"imputation": np.ones((1, 2, 1))}, gt, metrics)


if __name__ == "__main__":
    unittest.main()


def test_dual_scale_metrics_share_masks_and_entry_points(tmp_path):
    import json

    import h5py
    from ai4ts.data_protocols.preparation.scaling import fit_scaler, state_sha256, transform_values

    from pypots.cli.benchmark import compute_metrics
    from pypots.cli.evaluate import evaluate_imputation_forecasting, load_imputation_ground_truth

    state = fit_scaler([[0, 100], [2, 300]], ["small", "large"])
    target = np.array([[[0.0, 0.0], [1.0, np.nan], [np.nan, np.nan]]])
    mask = np.array([[[1, 1], [1, 0], [0, 0]]], dtype=bool)
    gt = {"X_ori": target, "X": target.copy(), "valid_mask": np.array([[[1, 1], [1, 1], [0, 0]]])}
    gt["X"][mask] = np.nan
    predictions = {"imputation": target + 1}
    path = tmp_path / "val.h5"
    save_dict_into_h5(gt, str(path))
    with h5py.File(path, "a") as handle:
        handle.attrs["scaler_state"] = json.dumps(state)
        handle.attrs["pypots_binding"] = json.dumps(
            {
                "preprocessing": "standard-v1",
                "scaler_sha256": state_sha256(state),
                "feature_columns": ["small", "large"],
            }
        )
    scores = evaluate_imputation_forecasting(
        "imputation", predictions, load_imputation_ground_truth(path), ["mae", "mse", "rmse"]
    )
    assert scores == compute_metrics("imputation", predictions, str(path), ["mae", "mse", "rmse"])
    error = (
        transform_values(predictions["imputation"], state, inverse=True) - transform_values(target, state, inverse=True)
    )[mask]
    assert scores["mae"] == 1 and scores["scored_positions"] == 3
    assert scores["raw"]["mae"] == np.abs(error).mean()
    assert scores["raw"]["mse"] == (error**2).mean()
    assert scores["per_feature"][0]["scored_positions"] == 2
    assert scores["per_feature"][1]["raw"]["mae"] == 100
    with h5py.File(path, "a") as handle:
        state["scale"][0] = 2
        handle.attrs["scaler_state"] = json.dumps(state)
    with pytest.raises(ValueError, match="binding"):
        compute_metrics("imputation", predictions, str(path), ["mae"])

"""
Test cases for the CLI command `pypots.cli.benchmark`.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import shutil
import tempfile
import unittest
from pathlib import Path

import click
import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from sklearn.metrics import roc_auc_score

from pypots.cli.benchmark import _compute_metrics, _resolve_output_path, benchmark
from pypots.data.saving.h5 import save_dict_into_h5
from tests.cli.config import PROJECT_ROOT_DIR
from tests.global_test_config import (
    GENERAL_H5_TEST_SET_PATH,
    GENERAL_H5_TRAIN_SET_PATH,
    GENERAL_H5_VAL_SET_PATH,
    N_FEATURES,
    N_PRED_STEPS,
    N_STEPS,
)


class TestPyPOTSCLIBenchmark(unittest.TestCase):
    os.chdir(PROJECT_ROOT_DIR)

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(dir=PROJECT_ROOT_DIR)
        self.config_path = os.path.join(self.temp_dir, "benchmark_config.yaml")
        config = {
            "task": "imputation",
            "models": [
                {
                    "name": "Mean",
                    "params": {
                        "n_steps": N_STEPS + N_PRED_STEPS,
                        "n_features": N_FEATURES,
                    },
                },
                {
                    "name": "Median",
                    "params": {
                        "n_steps": N_STEPS + N_PRED_STEPS,
                        "n_features": N_FEATURES,
                    },
                },
            ],
            "data": {
                "train_set": GENERAL_H5_TRAIN_SET_PATH,
                "val_set": GENERAL_H5_VAL_SET_PATH,
                "test_set": GENERAL_H5_TEST_SET_PATH,
            },
            "metrics": ["mse", "mae"],
        }
        with open(self.config_path, "w") as f:
            yaml.dump(config, f)

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @pytest.mark.xdist_group(name="cli-benchmark")
    def test_0_benchmark(self):
        runner = CliRunner()
        result = runner.invoke(
            benchmark,
            ["--config", self.config_path, "--seed", "2023"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    def test_1_config_output_is_contained(self):
        nested = Path(self.temp_dir) / "results" / "benchmark.json"
        resolved = _resolve_output_path(self.config_path, "results/benchmark.json", None)
        assert resolved == str(nested.resolve())

    def test_2_config_output_rejects_traversal(self):
        with pytest.raises(click.BadParameter, match="must stay within the config directory"):
            _resolve_output_path(self.config_path, "../benchmark.json", None)

    def test_3_cli_output_may_explicitly_leave_config_directory(self):
        outside = Path(self.temp_dir).parent / "explicit-benchmark.json"
        resolved = _resolve_output_path(self.config_path, "ignored.json", str(outside))
        assert resolved == str(outside.resolve())

    def test_4_imputation_metrics_use_masked_positions(self):
        test_set = os.path.join(self.temp_dir, "test.h5")
        for natural_nan in (False, True):
            X_ori = np.arange(1.0, 9.0).reshape(1, 4, 2)
            if natural_nan:
                X_ori[0, 0, 0] = np.nan
            X = X_ori.copy()
            X[0, 1, 0] = X[0, 2, 1] = np.nan  # the artificially masked values are 3 and 6
            imputation = np.nan_to_num(X_ori)
            imputation[0, 1, 0], imputation[0, 2, 1] = 4, 9  # absolute errors 1 and 3
            save_dict_into_h5({"X": X, "X_ori": X_ori}, test_set)

            metrics = _compute_metrics("imputation", {"imputation": imputation}, test_set, ["mae"])

            assert metrics["mae"] == pytest.approx(2.0)

    def test_5_classification_metrics_use_labels_and_scores(self):
        test_set = os.path.join(self.temp_dir, "test.h5")
        y = np.array([0, 1, 2, 2, 1, 0])
        proba = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.2, 0.5, 0.3],
                [0.1, 0.3, 0.6],
                [0.2, 0.1, 0.7],
                [0.5, 0.4, 0.1],
                [0.6, 0.3, 0.1],
            ]
        )
        # TS2Vec returns the SVM decision values of two classes as a 1D array, its labels change at 0
        y_binary = np.array([0, 1, 1, 1, 0, 1])
        decision = np.array([-0.7, 0.3, 0.8, 0.2, 0.1, -0.4])
        for targets, labels, scores, positive_scores in (
            (y, proba.argmax(axis=1), proba, proba[:, 1]),
            (y_binary, (decision > 0).astype(int), decision, decision),
        ):
            save_dict_into_h5({"y": targets}, test_set)
            results = {"classification": labels, "classification_proba": scores}

            # no requested metric matches in the second call, so all of them are returned
            for metrics_list in (["accuracy", "recall", "roc_auc"], ["mse", "mae"]):
                metrics = _compute_metrics("classification", results, test_set, metrics_list)

                assert metrics["accuracy"] == pytest.approx((labels == targets).mean())
                assert metrics["recall"] == pytest.approx((labels[targets == 1] == 1).mean())
                assert metrics["roc_auc"] == pytest.approx(roc_auc_score(targets == 1, positive_scores))

    def test_6_anomaly_detection_metrics_accept_labels_per_time_step(self):
        test_set = os.path.join(self.temp_dir, "test.h5")
        save_dict_into_h5({"y": np.array([[0, 1, 0], [0, 0, 1]])}, test_set)
        results = {"anomaly_detection": np.array([0, 1, 0, 0, 0, 0])}  # five of six steps are right

        metrics = _compute_metrics("anomaly_detection", results, test_set, ["accuracy", "recall"])

        assert metrics["accuracy"] == pytest.approx(5 / 6)
        assert metrics["recall"] == pytest.approx(0.5)


if __name__ == "__main__":
    unittest.main()

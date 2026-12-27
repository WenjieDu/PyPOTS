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

from pypots.cli.benchmark import benchmark, compute_metrics, resolve_output_path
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
        resolved = resolve_output_path(self.config_path, "results/benchmark.json", None)
        assert resolved == str(nested.resolve())

    def test_2_config_output_rejects_traversal(self):
        with pytest.raises(click.BadParameter, match="must stay within the config directory"):
            resolve_output_path(self.config_path, "../benchmark.json", None)

    def test_3_cli_output_may_explicitly_leave_config_directory(self):
        outside = Path(self.temp_dir).parent / "explicit-benchmark.json"
        resolved = resolve_output_path(self.config_path, "ignored.json", str(outside))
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

            metrics = compute_metrics("imputation", {"imputation": imputation}, test_set, ["mae"])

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

            metrics = compute_metrics("classification", results, test_set, ["accuracy", "recall", "roc_auc"])

            assert metrics["accuracy"] == pytest.approx((labels == targets).mean())
            assert metrics["recall"] == pytest.approx((labels[targets == 1] == 1).mean())
            assert metrics["roc_auc"] == pytest.approx(roc_auc_score(targets == 1, positive_scores))

    def test_6_anomaly_detection_metrics_accept_labels_per_time_step(self):
        test_set = os.path.join(self.temp_dir, "test.h5")
        save_dict_into_h5({"y": np.array([[0, 1, 0], [0, 0, 1]])}, test_set)
        results = {"anomaly_detection": np.array([0, 1, 0, 0, 0, 0])}  # five of six steps are right

        metrics = compute_metrics("anomaly_detection", results, test_set, ["accuracy", "recall"])

        assert metrics["accuracy"] == pytest.approx(5 / 6)
        assert metrics["recall"] == pytest.approx(0.5)


def _artifact_config(tmp_path):
    import json

    import numpy as np
    import pandas as pd

    from pypots.cli.data import prepare_with_pipeline
    from pypots.utils.logging import logger

    source = tmp_path / "source.csv"
    values = np.sin(np.arange(60) / 5.0)
    values[10] = np.nan
    pd.DataFrame({"x": values, "z": np.arange(60) / 60.0}).to_csv(source, index=False)
    paths = {}
    for role, rows in [("train", list(range(42))), ("val", list(range(42, 48)))]:
        path = tmp_path / f"{role}.h5"
        prepare_with_pipeline(
            str(source),
            str(path),
            "imputation",
            role,
            0.5,
            8,
            2024,
            logger,
            row_indices=rows,
            split_info={"role": role},
        )
        paths[role] = str(path)
    cfg = {
        "task": "imputation",
        "device": "cpu",
        "seed": 2024,
        "models": [
            {"name": "LOCF", "params": {}},
            {
                "name": "SAITS",
                "params": {
                    "n_steps": 8,
                    "n_features": 2,
                    "n_layers": 1,
                    "d_model": 8,
                    "n_heads": 2,
                    "d_k": 4,
                    "d_v": 4,
                    "d_ffn": 16,
                    "epochs": 2,
                    "patience": 1,
                    "batch_size": 4,
                    "verbose": False,
                },
            },
        ],
        "data": {"train_set": paths["train"], "val_set": paths["val"], "test_set": paths["val"]},
        "metrics": ["mae", "mse", "rmse"],
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    return config, paths


def test_candidate_artifacts_and_reload(tmp_path, monkeypatch):
    import json

    import h5py
    import numpy as np

    from pypots.data.saving.h5 import load_dict_from_h5
    from pypots.imputation import LOCF, SAITS

    monkeypatch.setattr(LOCF, "fit", lambda *args, **kwargs: pytest.fail("LOCF must not fit"))
    config, paths = _artifact_config(tmp_path)
    artifacts = tmp_path / "candidates"
    result = CliRunner().invoke(
        benchmark, ["--config", str(config), "--artifacts_dir", str(artifacts)], catch_exceptions=False
    )
    assert result.exit_code == 0
    assert json.loads((artifacts / "failures.json").read_text()) == {}
    assert set(json.loads((artifacts / "results.json").read_text())["results"]) == {"LOCF", "SAITS"}
    assert not (artifacts / "LOCF" / "model.pypots").exists()
    saved = json.loads((artifacts / "SAITS" / "config.json").read_text())
    assert saved["params"]["epochs"] == 2
    model = SAITS(**saved["params"])
    model.load(str(artifacts / "SAITS" / "model.pypots"))
    expected = load_dict_from_h5(str(artifacts / "SAITS" / "predictions.h5"))["imputation"]
    np.testing.assert_allclose(model.predict(paths["val"])["imputation"], expected, rtol=1e-5, atol=1e-5)
    with h5py.File(artifacts / "SAITS" / "predictions.h5") as predicted, h5py.File(paths["val"]) as inputs:
        assert predicted.attrs["pypots_binding"] == inputs.attrs["pypots_binding"]
        assert predicted.attrs["split_role"] == "val"
        assert len(predicted.attrs["input_sha256"]) == 64


def test_failed_candidate_preserves_completed_artifacts(tmp_path, monkeypatch):
    import json

    from pypots.imputation import SAITS

    def failed_fit(*args, **kwargs):
        raise RuntimeError("simulated neural failure")

    monkeypatch.setattr(SAITS, "fit", failed_fit)
    config, paths = _artifact_config(tmp_path)
    artifacts = tmp_path / "candidates"
    result = CliRunner().invoke(
        benchmark, ["--config", str(config), "--artifacts_dir", str(artifacts)], catch_exceptions=False
    )
    assert result.exit_code == 0
    assert (artifacts / "LOCF" / "predictions.h5").is_file()
    assert set(json.loads((artifacts / "results.json").read_text())["results"]) == {"LOCF"}
    assert "simulated neural failure" in json.loads((artifacts / "failures.json").read_text())["SAITS"]["message"]
    from pypots.cli.data import validate_bound_predictions
    from pypots.data.saving.h5 import load_dict_from_h5, save_dict_into_h5

    original = load_dict_from_h5(paths["val"])
    wrong = tmp_path / "wrong.h5"
    save_dict_into_h5(original, str(wrong))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_bound_predictions(str(artifacts / "LOCF" / "predictions.h5"), str(wrong))


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("task,expected", [("imputation", ["mse", "mae"]), ("classification", ["accuracy", "f1"])])
def test_metrics_left_out_follow_the_task(tmp_path, monkeypatch, task, expected):
    import json
    from types import SimpleNamespace

    from pypots.cli.workflows import benchmarking

    config, _ = _artifact_config(tmp_path)
    cfg = json.loads(config.read_text())
    del cfg["metrics"]
    config.write_text(json.dumps({**cfg, "task": task, "models": [{"name": "SAITS", "params": {}}]}))
    used = []
    model = SimpleNamespace(fit=lambda **data: None, predict=lambda data: {})
    monkeypatch.setattr(benchmarking, "check_constructor", lambda *args: None)
    monkeypatch.setattr(benchmarking, "instantiate_candidate", lambda *args: model)
    monkeypatch.setattr(benchmarking, "compute_metrics", lambda task, results, test, names: used.extend(names) or {})
    benchmarking.run_benchmark(str(config), None, None, None, None)
    assert set(expected) <= set(used) and ("mse" in used) == (task == "imputation")

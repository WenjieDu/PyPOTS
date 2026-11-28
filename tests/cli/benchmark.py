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
import pytest
import yaml
from click.testing import CliRunner

from pypots.cli.benchmark import _resolve_output_path, benchmark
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


def _artifact_config(tmp_path):
    import json

    import numpy as np
    import pandas as pd

    from pypots.cli.data import _prepare_with_pipeline
    from pypots.utils.logging import logger

    source = tmp_path / "source.csv"
    values = np.sin(np.arange(60) / 5.0)
    values[10] = np.nan
    pd.DataFrame({"x": values, "z": np.arange(60) / 60.0}).to_csv(source, index=False)
    paths = {}
    for role, rows in [("train", list(range(42))), ("val", list(range(42, 48)))]:
        path = tmp_path / f"{role}.h5"
        _prepare_with_pipeline(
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
    from pypots.cli.data import _validate_bound_predictions
    from pypots.data.saving.h5 import load_dict_from_h5, save_dict_into_h5

    original = load_dict_from_h5(paths["val"])
    wrong = tmp_path / "wrong.h5"
    save_dict_into_h5(original, str(wrong))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        _validate_bound_predictions(str(artifacts / "LOCF" / "predictions.h5"), str(wrong))


if __name__ == "__main__":
    unittest.main()

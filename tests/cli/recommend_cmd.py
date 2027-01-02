"""
Test cases for the CLI command `pypots.cli.recommend`.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.cli.recommend import recommend
from pypots.cli.train import train
from pypots.data.saving.h5 import save_dict_into_h5
from pypots.utils.tsa_cli_core import load_child
from tests.cli.config import PROJECT_ROOT_DIR


class TestPyPOTSCLIRecommend(unittest.TestCase):
    os.chdir(PROJECT_ROOT_DIR)

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.runner = CliRunner()

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @pytest.mark.xdist_group(name="cli-recommend")
    def test_0_recommend_with_dimensions(self):
        """Test recommend with explicit data dimensions."""
        result = self.runner.invoke(
            recommend,
            [
                "--task",
                "imputation",
                "--model",
                "SAITS",
                "--n_steps",
                "24",
                "--n_features",
                "10",
                "--n_samples",
                "500",
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert "Recommended Configuration" in result.output
        assert "n_steps: 24" in result.output
        assert "n_features: 10" in result.output
        assert len(result.output.splitlines()) <= 20

    @pytest.mark.xdist_group(name="cli-recommend")
    def test_1_recommend_from_h5(self):
        """Test recommend with an H5 data file."""
        np.random.seed(42)
        h5_path = os.path.join(self.temp_dir, "prepared_windows.h5")
        X = np.random.randn(100, 16, 8)
        X[np.random.rand(*X.shape) < 0.15] = np.nan
        save_dict_into_h5({"X": X}, h5_path)

        output_yaml = os.path.join(self.temp_dir, "config.yaml")
        result = self.runner.invoke(
            recommend,
            [
                "--task",
                "imputation",
                "--model",
                "SAITS",
                "--data",
                h5_path,
                "--output",
                output_yaml,
            ],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert os.path.exists(output_yaml)
        assert "Config saved to" in result.output

        # verify the YAML file
        import yaml

        with open(output_yaml) as f:
            config = yaml.safe_load(f)
        assert config["task"] == "imputation"
        assert config["model"]["name"] == "SAITS"
        assert config["model"]["n_steps"] == 16
        assert config["model"]["n_features"] == 8
        assert config["data"]["train_set"] == h5_path
        assert config["data"]["file_type"] == "hdf5"
        assert config["model"]["d_model"] == 64
        assert config["training"]["epochs"] == 200

        model = Mock()
        with (
            patch("pypots.cli.train.get_model_class", return_value=Mock(return_value=model)),
            patch("pypots.utils.random.set_random_seed"),
        ):
            trained = self.runner.invoke(train, ["--config", output_yaml])
        assert trained.exit_code == 0, repr(trained.exception)
        model.fit.assert_called_once_with(train_set=h5_path, val_set=None)

    @pytest.mark.xdist_group(name="cli-recommend")
    def test_2_recommend_rejects_csv(self):
        """Reject CSV at the CLI boundary with a useful error."""
        csv_path = os.path.join(self.temp_dir, "data.csv")
        with open(csv_path, "w") as f:
            f.write("value\n1\n2\n")

        result = self.runner.invoke(
            recommend,
            ["--task", "classification", "--model", "TimesNet", "--data", csv_path],
            catch_exceptions=False,
        )
        assert result.exit_code == 2, result.output
        assert "training H5" in result.output

    def test_recommend_rejects_non_training_split(self):
        h5_path = os.path.join(self.temp_dir, "windows.h5")
        with h5py.File(h5_path, "w") as handle:
            handle.attrs["split_role"] = "test"
            handle.create_dataset("X", data=np.ones((2, 3, 4)))

        result = self.runner.invoke(recommend, ["--task", "imputation", "--data", h5_path])
        assert result.exit_code == 1
        assert "test split" in result.output
        assert "Set --data to the prepared train.h5" in result.output

    @pytest.mark.xdist_group(name="cli-recommend")
    def test_3_recommend_default_model(self):
        """Test recommend uses default model when --model is not specified."""
        result = self.runner.invoke(
            recommend,
            ["--task", "imputation", "--n_steps", "48", "--n_features", "35"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output
        assert "SAITS" in result.output

    @pytest.mark.xdist_group(name="cli-recommend")
    def test_4_recommend_all_models(self):
        """Test recommend works for all supported model types."""
        models_tasks = [
            ("SAITS", "imputation"),
            ("TimesNet", "classification"),
            ("TEFN", "forecasting"),
            ("CRLI", "clustering"),
            ("TimeMixer", "anomaly_detection"),
        ]
        for model, task in models_tasks:
            result = self.runner.invoke(
                recommend,
                [
                    "--task",
                    task,
                    "--model",
                    model,
                    "--n_steps",
                    "24",
                    "--n_features",
                    "10",
                    "--n_samples",
                    "200",
                ],
                catch_exceptions=False,
            )
            assert result.exit_code == 0, f"Failed for {model}/{task}: {result.output}"


if __name__ == "__main__":
    unittest.main()


def test_forecasting_recommend_validates_models_on_h5(tmp_path):
    import json

    import yaml

    train_path = tmp_path / "train.h5"
    save_dict_into_h5(
        {"X": np.ones((16, 12, 2)), "X_pred": np.ones((16, 3, 1))},
        str(train_path),
    )
    with h5py.File(train_path, "a") as handle:
        handle.attrs["task_state"] = json.dumps({"target_features": ["pm"]})
    output = tmp_path / "configs"
    result = CliRunner().invoke(
        cli,
        [
            "recommend",
            "--task",
            "forecasting",
            "--data",
            str(train_path),
            "--models",
            "TEFN,DLinear",
            "--output_dir",
            str(output),
            "--device",
            "cpu",
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    records = {row["model"]: row for row in load_child(result.stdout)["data"]["models"]}
    details = {row["model"]: row for row in load_child(result.stdout)["data"]["unstable"]["probe_details"]}
    tefn = records["TEFN"]
    assert tefn["outcome"] == "ok"
    assert tefn["parameter_count"] > 0
    assert tefn["seconds_per_epoch"] == details["TEFN"]["train_seconds_per_epoch"] > 0
    assert details["TEFN"]["validation_seconds_per_epoch"] == 0
    # DLinear forecasts every channel and returns the leading target channels (PyPOTS #978)
    assert records["DLinear"]["outcome"] == "ok"
    assert yaml.safe_load((output / "DLinear.yaml").read_text())["model"]["n_pred_features"] == 1
    config = yaml.safe_load((output / "TEFN.yaml").read_text())
    assert config["model"]["n_pred_steps"] == 3
    assert config["model"]["n_pred_features"] == 1
    assert config["data"]["train_set"] == str(train_path)
    assert load_child(result.stdout)["data"]["data_properties"]["target_features"] == ["pm"]


def test_model_list_reports_capabilities():

    from pypots.model_docs import describe_model

    result = CliRunner().invoke(cli, ["model", "list", "--task", "forecasting", "--json"])
    assert result.exit_code == 0, result.output
    records = {row["model"]: row for row in load_child(result.stdout)["data"]["models"]}
    assert records["TEFN"]["capabilities"] == [
        {"capability": k, **v} for k, v in describe_model("forecasting", "TEFN")["capabilities"].items()
    ]
    assert (
        next(row for row in records["DLinear"]["capabilities"] if row["capability"] == "channel_mixing")["value"]
        == "unsupported"
    )
    result = CliRunner().invoke(cli, ["model", "list", "--task", "imputation", "--json"])
    assert result.exit_code == 0, result.output
    records = {row["model"]: row for row in load_child(result.stdout)["data"]["models"]}
    assert records["BRITS"]["capabilities"] == []


@pytest.mark.parametrize(
    "task,model,parameter",
    [
        ("classification", "SAITS", "n_classes"),
        ("classification", "TEFN", "n_classes"),
        ("clustering", "VaDER", "n_clusters"),
    ],
)
def test_recommendation_passes_the_number_of_classes_to_the_model(task, model, parameter):
    arguments = ["--task", task, "--model", model, "--n_steps", "24", "--n_features", "3", "--n_classes", "5"]
    result = CliRunner().invoke(cli, ["recommend", *arguments, "--json"])
    assert result.exit_code == 0, (result.output, result.exception)
    row = load_child(result.stdout)["data"]["models"][0]
    assert {"section": "model", "parameter": parameter, "value_text": "5"} in row["settings"]


def test_tide_recommendation_disables_the_deprecated_width():

    result = CliRunner().invoke(
        cli,
        ["recommend", "--task", "imputation", "--model", "TiDE", "--n_steps", "24", "--n_features", "3", "--json"],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    row = load_child(result.stdout)["data"]["models"][0]
    assert {"section": "model", "parameter": "d_model", "value_text": "null"} in row["settings"]

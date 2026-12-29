"""
Test the HPO CLI and its deprecated alias.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import pytest
import yaml
from click.testing import CliRunner

from pypots.cli.hpo import hpo
from pypots.cli.tune import tune
from tests.cli.config import PROJECT_ROOT_DIR
from tests.global_test_config import (
    GENERAL_H5_TRAIN_SET_PATH,
    GENERAL_H5_VAL_SET_PATH,
    N_FEATURES,
    N_PRED_STEPS,
    N_STEPS,
)


class TestPyPOTSCLIHPO(unittest.TestCase):
    os.chdir(PROJECT_ROOT_DIR)

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(dir=PROJECT_ROOT_DIR)
        self.config_path = os.path.join(self.temp_dir, "tune_config.yaml")
        config = {
            "task": "imputation",
            "model": {
                "name": "SAITS",
                "n_steps": N_STEPS + N_PRED_STEPS,
                "n_features": N_FEATURES,
                "n_heads": 1,
                "d_k": 8,
                "d_v": 8,
                "d_ffn": 32,
            },
            "search_space": {
                "n_layers": {"type": "int", "low": 1, "high": 2},
                "d_model": {"type": "categorical", "choices": [32, 64]},
            },
            "tuner": {
                "sampler": "TPE",
                "n_trials": 20,
                "direction": "minimize",
            },
            "training": {
                "epochs": 1,
            },
            "data": {
                "train_set": GENERAL_H5_TRAIN_SET_PATH,
                "val_set": GENERAL_H5_VAL_SET_PATH,
            },
        }
        with open(self.config_path, "w") as f:
            yaml.dump(config, f)

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @pytest.mark.xdist_group(name="cli-hpo")
    def test_0_hpo(self):
        runner = CliRunner()
        result = runner.invoke(hpo, ["--config", self.config_path], catch_exceptions=False)
        assert result.exit_code == 0, result.output

    def test_help_and_yaml_overrides(self):
        command = [sys.executable, "-m", "pypots.cli.pypots_cli"]
        top_help = subprocess.run([*command, "--help"], capture_output=True, text=True, check=True)
        assert re.search(r"(?m)^  hpo\s", top_help.stdout)
        assert not re.search(r"(?m)^  tune\s", top_help.stdout)
        help_result = subprocess.run([*command, "hpo", "--help"], capture_output=True, text=True, check=True)
        assert "hpo [OPTIONS]" in help_result.stdout
        assert "Run hyperparameter optimization for a PyPOTS model via Optuna" in help_result.stdout
        for option in ("--config", "--task", "--model", "--n_trials", "--device"):
            assert option in help_result.stdout

        with open(self.config_path) as file:
            config = yaml.safe_load(file)
        config["task"] = "classification"
        config["model"]["name"] = "Unused"
        config["tuner"]["sampler"] = "Grid"
        config["tuner"]["pruner"] = {"name": "PercentilePruner", "percentile": 25.0}
        config["search_space"]["n_layers"] = {"type": "categorical", "choices": [1]}
        config["search_space"]["d_model"] = {"type": "categorical", "choices": [32]}
        config["seed"] = 2023
        with open(self.config_path, "w") as file:
            yaml.safe_dump(config, file)

        args = [
            "--config",
            self.config_path,
            "--task",
            "imputation",
            "--model",
            "SAITS",
            "--n_trials",
            "1",
            "--device",
            "cpu",
        ]
        run = subprocess.run([*command, "hpo", *args], capture_output=True, text=True, check=True)
        alias = subprocess.run([*command, "tune", *args], capture_output=True, text=True, check=True)
        assert alias.stdout == run.stdout
        alias_notice, alias_stderr = alias.stderr.split("\n", 1)
        assert "'pypots-cli tune' is deprecated" in alias_notice
        assert "'pypots-cli hpo'" in alias_notice
        assert "#592" in alias_notice
        alias_help = subprocess.run([*command, "tune", "--help"], capture_output=True, text=True, check=True)
        assert alias_help.stdout.replace("tune [OPTIONS]", "hpo [OPTIONS]", 1) == help_result.stdout
        assert alias_help.stderr.splitlines() == [alias_notice]
        timestamp = r"(?m)^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d "
        assert re.sub(timestamp, "", alias_stderr) == re.sub(timestamp, "", run.stderr)
        output = run.stdout + run.stderr
        assert "Optuna Hyperparameter Optimization Complete" in output
        with open(os.path.join(self.temp_dir, "training.log"), encoding="utf-8") as file:
            assert "PercentilePruner" in file.read()
        assert "Best trial number : 0" in output
        assert "All trials (1 total):" in output
        assert "Trial           Value  State       Params" in output
        assert "COMPLETE" in output

        with pytest.warns(FutureWarning, match=r"'pypots-cli tune' is deprecated"):
            python_alias = CliRunner().invoke(tune, args, catch_exceptions=False)
        assert python_alias.exit_code == 0, python_alias.output


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("space_option", [{}, {"search_space": {}}])
def test_hpo_requires_search_space_with_guide_link(tmp_path, space_option):
    config = tmp_path / "hpo.yaml"
    config.write_text(yaml.safe_dump({"task": "imputation", "model": {"name": "SAITS"}, **space_option}))
    result = CliRunner().invoke(hpo, ["--config", str(config)])
    assert result.exit_code == 1
    assert isinstance(result.exception, AssertionError)
    assert "non-empty 'search_space'" in str(result.exception)
    assert "https://docs.pypots.com/en/latest/hyperparameter_tuning.html" in str(result.exception)

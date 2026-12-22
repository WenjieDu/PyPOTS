"""
Test cases for the CLI command `pypots.cli.model`.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import unittest

import pytest
from click.testing import CliRunner

from pypots.cli.model import model
from pypots.cli.utils import generate_model_config_template, get_model_init_params, list_available_models
from tests.cli.config import PROJECT_ROOT_DIR


class TestPyPOTSCLIModel(unittest.TestCase):
    os.chdir(PROJECT_ROOT_DIR)

    @pytest.mark.xdist_group(name="cli-model")
    def test_0_list(self):
        runner = CliRunner()
        result = runner.invoke(model, ["list"], catch_exceptions=False)
        assert result.exit_code == 0, result.output

    @pytest.mark.xdist_group(name="cli-model")
    def test_1_list_with_task(self):
        runner = CliRunner()
        result = runner.invoke(model, ["list", "--task", "imputation"], catch_exceptions=False)
        assert result.exit_code == 0, result.output

    @pytest.mark.xdist_group(name="cli-model")
    def test_2_describe(self):
        runner = CliRunner()
        result = runner.invoke(
            model,
            ["describe", "--name", "SAITS", "--task", "imputation"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    @pytest.mark.xdist_group(name="cli-model")
    def test_3_config(self):
        runner = CliRunner()
        result = runner.invoke(
            model,
            ["config", "--name", "SAITS", "--task", "imputation"],
            catch_exceptions=False,
        )
        assert result.exit_code == 0, result.output

    @pytest.mark.xdist_group(name="cli-model")
    def test_4_config_values_are_loadable(self):
        # class and tuple defaults must not be written as strings, `train` can't use those
        template = generate_model_config_template("imputation", "SAITS")
        assert template["training"]["optimizer"] == {"name": "Adam"}
        assert "training_loss" not in template["training"]
        assert "validation_metric" not in template["training"]

        template = generate_model_config_template("imputation", "USGAN")
        assert "G_optimizer" not in template["model"]
        assert "D_optimizer" not in template["model"]

        template = generate_model_config_template("imputation", "GPVAE")
        assert template["model"]["encoder_sizes"] == [64, 64]

    @pytest.mark.xdist_group(name="cli-model")
    def test_5_config_lists_required_params(self):
        for task, models in list_available_models().items():
            for name in models:
                template = generate_model_config_template(task, name)
                params = get_model_init_params(task, name)
                required = {k for k, v in params.items() if "default" not in v}
                missing = required - set(template["model"]) - set(template["training"])
                assert not missing, f"{task}/{name} misses {missing}"


if __name__ == "__main__":
    unittest.main()

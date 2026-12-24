"""
Test cases for the CLI command `pypots.cli.model`.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
import unittest
from collections import Counter
from functools import wraps

import pytest
from click.testing import CliRunner

from pypots.cli.model import model
from pypots.cli.pypots_cli import cli
from pypots.cli.utils import generate_model_config_template, get_model_init_params
from pypots.model_docs import describe_model, parse_model_docstring
from pypots.utils._model_registry import get_model_class, list_available_models
from pypots.utils.tsa_cli_core import load_child
from pypots.version import __version__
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


@pytest.mark.parametrize("task_args", [[], ["--task", "imputation"]])
def test_model_list_json(task_args):
    result = CliRunner().invoke(cli, ["model", "list", "--json", *task_args])

    assert result.exit_code == 0, result.output
    rows = load_child(result.stdout)["data"]["models"]
    expected = {"task": "imputation", "model": "SAITS", "summary": "The PyTorch implementation of the SAITS model."}
    assert any(expected.items() <= row.items() for row in rows)
    assert {row["task"] for row in rows} == (
        {"imputation"}
        if task_args
        else {"imputation", "forecasting", "classification", "clustering", "anomaly_detection", "representation"}
    )


def test_model_describe_json_with_reference_and_capabilities(monkeypatch):
    from pypots.imputation import SAITS

    def fail_if_constructed(*args, **kwargs):
        pytest.fail("The docs query must not construct a model")

    monkeypatch.setattr(SAITS, "__init__", wraps(SAITS.__init__)(fail_if_constructed))
    result = CliRunner().invoke(cli, ["model", "describe", "--task", "imputation", "--name", "SAITS", "--json"])

    assert result.exit_code == 0, result.output
    info = load_child(result.stdout)["data"]
    assert (info["task"], info["model"], info["class_path"], info["package_version"]) == (
        "imputation",
        "SAITS",
        "pypots.imputation.saits.model.SAITS",
        __version__,
    )
    assert info["summary"] == "The PyTorch implementation of the SAITS model."
    assert info["references"] == [
        {
            "key": "du2023SAITS",
            "resolved": True,
            "title": "SAITS: Self-Attention-based Imputation for Time Series",
            "authors": ["Wenjie Du", "David Cote", "Yan Liu"],
            "year": "2023",
            "venue": "Expert Systems with Applications",
            "url": "https://arxiv.org/abs/2202.08516",
        }
    ]
    assert info["parameters"][0] == {
        "name": "n_steps",
        "type": "int",
        "required": True,
        "default_text": None,
        "description": "The number of time steps in the time-series data sample.",
        "documented": True,
    }
    params = {param["name"]: param for param in info["parameters"]}
    assert params["training_loss"]["type"] == "Criterion | type"
    assert params["training_loss"]["default_text"] == '"MAE"'
    assert params["patience"]["default_text"] == "null"
    assert params["patience"]["type"] == "int | None"
    assert params["patience"]["required"] is False
    assert "torch.device" in params["device"]["description"]
    assert ":class:" not in params["device"]["description"]
    assert info["capabilities"] == [
        {"capability": k, **v} for k, v in describe_model("imputation", "SAITS")["capabilities"].items()
    ]
    assert next(row for row in info["capabilities"] if row["capability"] == "training")["value"] == "from_scratch"
    assert info["io"]["source"] == "task_contract"
    assert info["io"]["fit"] == {"train_keys": ["X"], "validation_keys": ["X"]}
    assert info["io"]["predict"] == {"input_keys": ["X"], "output_keys": ["imputation"]}


def test_model_describe_json_without_capabilities():
    result = CliRunner().invoke(cli, ["model", "describe", "--task", "imputation", "--name", "BRITS", "--json"])

    assert result.exit_code == 0, result.output
    info = load_child(result.stdout)["data"]
    assert info["capabilities"] == []
    assert info["io"] == {
        "source": "task_contract",
        "fit": {"train_keys": ["X"], "validation_keys": ["X"]},
        "predict": {"input_keys": ["X"], "output_keys": ["imputation"]},
    }


@pytest.mark.parametrize("name", ["UnknownModel", "__all__"])
def test_model_describe_json_unknown_model(name):
    result = CliRunner().invoke(cli, ["model", "describe", "--task", "imputation", "--name", name, "--json"])

    assert result.exit_code != 0
    assert name in load_child(result.stdout)["diagnostics"][0]["message"]


if __name__ == "__main__":
    unittest.main()


def test_capabilities_profile_and_text():
    runner = CliRunner()
    args = ["--task", "forecasting", "--name", "FITS"]
    result = runner.invoke(cli, ["model", "profile", *args, "--json"])
    assert result.exit_code == 0, result.output
    assert load_child(result.stdout)["data"] == {
        "capabilities": [
            {"capability": k, **v} for k, v in describe_model("forecasting", "FITS")["capabilities"].items()
        ]
    }
    result = runner.invoke(cli, ["model", "describe", *args])
    assert result.exit_code == 0, result.output
    assert result.output.count("Capabilities:") == 1
    assert "channel_mixing: unsupported" in result.output
    result = runner.invoke(cli, ["model", "describe", "--task", "imputation", "--name", "BRITS"])
    assert result.exit_code == 0
    assert "No capabilities declared" in result.output


@pytest.mark.parametrize(
    ("name", "parameter", "line"),
    [
        (
            "TimesNet",
            "top_k",
            "Suggested tuning range: 1 to 6 (linear). At most (n_steps + n_pred_steps) // 2.",
        ),
        (
            "SegRNN",
            "seg_len",
            (
                "Decision parameter: choose a positive segment length for the time scale of interest "
                "that divides n_steps and n_pred_steps."
            ),
        ),
    ],
)
def test_model_describe_displays_parameter_guidance_as_text(name, parameter, line):
    args = ["model", "describe", "--task", "forecasting", "--name", name]
    runner = CliRunner()
    text = runner.invoke(cli, args)
    assert text.exit_code == 0, text.output
    assert line in " ".join(text.output.split())

    result = runner.invoke(cli, [*args, "--json"])
    assert result.exit_code == 0, result.output
    document = load_child(result.stdout)["data"]
    parameters = {item["name"]: item for item in document["parameters"]}
    assert line in parameters[parameter]["description"]
    assert "Suggested tuning range:" not in parameters["d_model"]["description"]
    assert "Decision parameter:" not in parameters["d_model"]["description"]
    assert "recommended_search_space" not in document


def test_model_docstrings_classify_each_parameter_with_tuning_guidance_once():
    markers = ("Suggested tuning range:", "Decision parameter:")
    totals = Counter()
    for task, models in list_available_models().items():
        for name in models:
            docstring = get_model_class(task, name).__doc__
            descriptions = parse_model_docstring(docstring)["parameters"]
            classified = Counter()
            for key, parameter in descriptions.items():
                text = parameter["description"]
                counts = {marker: text.count(marker) for marker in markers}
                assert sum(counts.values()) <= 1, (task, name, key, text)
                classified.update(counts)
            assert all(docstring.count(marker) == classified[marker] for marker in markers), (task, name)
            totals.update(classified)
    # Preserve coverage of the parameters reviewed when the guide was introduced.
    assert totals == {"Suggested tuning range:": 188, "Decision parameter:": 191}

"""Check forecasting recommendations against the backtest constructor and core."""

import json

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from pypots.cli.pypots_cli import cli
from pypots.cli.utils import list_available_models
from pypots.forecasting.backtest.candidates import (
    IneligibleCandidate,
    _candidate_model_class,
    _probe_forward,
    build_candidate,
    forecast_config,
    forecast_properties,
)
from pypots.model_docs import parse_model_docstring
from pypots.model_recommendation import recommend_hyperparams
from pypots.utils.tsa_cli_core import load_child


def _from_scratch_forecasters():
    for name in list_available_models("forecasting")["forecasting"]:
        try:
            model_class = _candidate_model_class(name)
        except IneligibleCandidate:
            continue
        if parse_model_docstring(model_class.__doc__)["capabilities"]["training"]["value"] == "from_scratch":
            yield name


def _assert_no_architecture_placeholders(model_config):
    assert not [name for name, value in model_config.items() if isinstance(value, str) and value.startswith("<")]


@pytest.mark.parametrize("name", list(_from_scratch_forecasters()))
@pytest.mark.parametrize("features,samples", [(1, 40), (11, 6000)])
@pytest.mark.parametrize(
    "steps,horizon", [(24, 6), (24, 24), (48, 96), (96, 24), (168, 48), pytest.param(512, 96, marks=pytest.mark.slow)]
)
def test_from_scratch_forecasting_defaults(name, features, samples, steps, horizon):
    rng = np.random.default_rng(42)
    data = {
        "X": rng.random((1, steps, features), dtype=np.float32),
        "X_pred": rng.random((1, horizon, 1), dtype=np.float32),
    }
    properties = {**forecast_properties(data), "n_samples": samples}
    config = recommend_hyperparams("forecasting", name, **properties)
    _assert_no_architecture_placeholders(config["model"])
    model = build_candidate(name, forecast_config(name, properties), data, "cpu", seed=42, max_epochs=1)
    inputs = {
        **{key: torch.from_numpy(value) for key, value in data.items()},
        "missing_mask": torch.ones_like(torch.from_numpy(data["X"])),
        "X_pred_missing_mask": torch.ones_like(torch.from_numpy(data["X_pred"])),
    }
    model.model.eval()
    with torch.inference_mode():
        result = _probe_forward(model.model, inputs)
    assert result["forecasting"].shape == data["X_pred"].shape
    assert torch.isfinite(result["forecasting"]).all()


def test_forecasting_defaults_in_text_and_json():
    args = [
        "recommend",
        "--task",
        "forecasting",
        "--model",
        "Transformer",
        "--n_steps",
        "96",
        "--n_features",
        "11",
        "--n_samples",
        "6000",
    ]
    runner = CliRunner()
    text = runner.invoke(cli, args)
    assert text.exit_code == 0, text.output
    assert "n_encoder_layers: 6" in text.stdout
    result = runner.invoke(cli, [*args, "--json"])
    assert result.exit_code == 0, result.output
    settings = load_child(result.stdout)["data"]["models"][0]["settings"]
    config = {"model": {s["parameter"]: json.loads(s["value_text"]) for s in settings if s["section"] == "model"}}
    # Without --data the CLI has no horizon, so it leaves the task's own placeholders for the user.
    assert all(str(config["model"].pop(key)).startswith("<") for key in ("n_pred_steps", "n_pred_features"))
    _assert_no_architecture_placeholders(config["model"])
    assert config["model"]["d_k"] == config["model"]["d_model"] // config["model"]["n_heads"]


def test_missing_horizon_stays_a_placeholder():
    config = recommend_hyperparams("forecasting", "FiLM", n_steps=96, n_features=3, n_samples=1000)["model"]
    assert str(config["n_pred_steps"]).startswith("<")
    assert str(config["multiscale"]).startswith("<")
    assert config["window_size"] == [256]


@pytest.mark.parametrize("name", ["DLinear", "FiLM"])
def test_recommendation_omits_deprecated_d_model(name):
    config = recommend_hyperparams("forecasting", name, n_steps=96, n_features=3, n_samples=1000, n_pred_steps=24)
    assert config["model"].get("d_model") is None

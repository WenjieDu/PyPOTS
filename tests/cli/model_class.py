"""Tests for training and predicting with a user-written model class via --model-class."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from pypots.cli.predict import predict
from pypots.cli.train import train
from pypots.data.saving.h5 import save_dict_into_h5

USER_MODEL = """
from torch import nn

from pypots.forecasting.base import BaseNNForecaster
from pypots.nn.modules import ModelCore
from pypots.nn.modules.loss import MSE
from pypots.optim import Adam


class _Core(ModelCore):
    def __init__(self, n_steps, n_features, n_pred_steps, n_pred_features, loss):
        super().__init__()
        self.time = nn.Linear(n_steps, n_pred_steps)
        self.head = nn.Linear(n_features, n_pred_features)
        self.loss = loss

    def forward(self, inputs, calc_criterion=False):
        y = self.head(self.time(inputs["X"].transpose(1, 2)).transpose(1, 2))
        out = {"forecasting": y}
        if calc_criterion:
            out["loss" if self.training else "metric"] = self.loss(y, inputs["X_pred"], inputs["X_pred_missing_mask"])
        return out


class LinearForecaster(BaseNNForecaster):
    def __init__(self, n_steps, n_features, n_pred_steps, n_pred_features, epochs=1, batch_size=8,
                 saving_path=None, device=None, verbose=False):
        super().__init__(training_loss=MSE, validation_metric=MSE, batch_size=batch_size, epochs=epochs,
                         saving_path=saving_path, device=device, verbose=verbose)
        self.n_steps, self.n_features, self.n_pred_steps, self.n_pred_features = (
            n_steps, n_features, n_pred_steps, n_pred_features)
        self.model = _Core(n_steps, n_features, n_pred_steps, n_pred_features, self.training_loss)
        self._send_model_to_given_device()
        self.optimizer = Adam()
        self.optimizer.init_optimizer(self.model.parameters())


class NotAModel:
    pass
"""


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "user_model.py").write_text(USER_MODEL, encoding="utf-8")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(16, 10, 3))
    X[rng.random(X.shape) < 0.1] = np.nan
    save_dict_into_h5({"X": X, "X_pred": rng.normal(size=(16, 4, 1))}, str(tmp_path), "train.h5")
    save_dict_into_h5({"X": X}, str(tmp_path), "test.h5")
    config = {"task": "forecasting", "model": {"n_steps": 10, "n_features": 3, "n_pred_steps": 4, "n_pred_features": 1}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return tmp_path


def test_train_and_predict_user_model(workspace):
    runner = CliRunner()
    reference = f"{workspace / 'user_model.py'}:LinearForecaster"
    common = ["--config", str(workspace / "config.json"), "--model-class", reference, "--device", "cpu"]
    result = runner.invoke(
        train, [*common, "--train_set", str(workspace / "train.h5"), "--saving_path", str(workspace / "runs")]
    )
    assert result.exit_code == 0, result.output
    (checkpoint,) = Path(workspace / "runs").rglob("LinearForecaster.pypots")  # tensorboard files also end in .pypots
    result = runner.invoke(
        predict,
        [
            *common,
            "--model_path",
            str(checkpoint),
            "--test_set",
            str(workspace / "test.h5"),
            "--output",
            str(workspace / "pred.h5"),
        ],
    )
    assert result.exit_code == 0, result.output
    with h5py.File(workspace / "pred.h5", "r") as handle:
        assert handle["forecasting"].shape == (16, 4, 1)


@pytest.mark.parametrize(
    "reference,message",
    [
        ("user_model.py:NotAModel", "not a class derived from BaseForecaster or BaseNNForecaster"),
        ("user_model.py:Missing", "not a class derived from BaseForecaster or BaseNNForecaster"),
        ("missing_file.py:LinearForecaster", "could not import"),
        ("no_separator", "expected FILE.py:Class"),
    ],
)
def test_rejects_invalid_references(workspace, reference, message):
    source = reference if reference == "no_separator" else str(workspace / reference)
    result = CliRunner().invoke(
        train,
        [
            "--config",
            str(workspace / "config.json"),
            "--model-class",
            source,
            "--train_set",
            str(workspace / "train.h5"),
        ],
    )
    assert result.exit_code != 0 and message in result.output


def test_rejects_combination_with_model_name(workspace):
    result = CliRunner().invoke(
        train,
        [
            "--config",
            str(workspace / "config.json"),
            "--model",
            "TEFN",
            "--model-class",
            f"{workspace / 'user_model.py'}:LinearForecaster",
        ],
    )
    assert result.exit_code != 0 and "cannot be combined" in result.output


def test_train_model_class_uses_explicit_log_directory_without_config(workspace):
    source = workspace / "user_model.py"
    source.write_text(
        USER_MODEL
        + "\n\nclass DefaultForecaster(LinearForecaster):\n"
        + "    def __init__(self):\n"
        + "        super().__init__(10, 3, 4, 1, device='cpu')\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    args = [
        "--task",
        "forecasting",
        "--model-class",
        f"{source}:DefaultForecaster",
        "--train_set",
        str(workspace / "train.h5"),
    ]
    result = runner.invoke(train, args)
    assert result.exit_code == 2, (result.output, result.exception)
    assert "Provide --saving_path when training without --config" in result.output

    log_dir = workspace / "logs"
    result = runner.invoke(train, [*args, "--saving_path", str(log_dir)])
    assert result.exit_code == 0, (result.output, result.exception)
    assert (log_dir / "training.log").is_file()

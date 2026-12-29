"""
Test cases for the training_time_limit option of neural-network models.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest

import pypots
from pypots.base import BaseNNModel
from pypots.forecasting import DLinear


def _nn_model_classes():
    classes = {}
    root = Path(pypots.__file__).parent
    for path in sorted(root.rglob("model.py")):
        parts = path.relative_to(root).parts
        if "template" in parts or any(part.endswith("_indev") for part in parts):  # skip templates and WIP modules
            continue
        name = ".".join(("pypots", *parts[:-1], "model"))
        try:
            imported = importlib.import_module(name)
        except ImportError:  # optional dependencies
            continue
        for _, cls in inspect.getmembers(imported, inspect.isclass):
            if issubclass(cls, BaseNNModel) and not inspect.isabstract(cls) and cls.__module__ == name:
                classes[f"{cls.__module__}.{cls.__name__}"] = cls
    return classes


def test_every_nn_model_exposes_training_time_limit_defaulting_to_none():
    classes = _nn_model_classes()
    assert len(classes) > 50
    explicit, forwarded = {}, []
    for name, cls in classes.items():
        parameters = inspect.signature(cls).parameters
        if "training_time_limit" in parameters:
            explicit[name] = parameters["training_time_limit"]
        elif any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            forwarded.append(name)  # e.g. LIFTS forecasting forwards its options to the shared LIFTS initializer
        else:
            raise AssertionError(f"{name} does not accept training_time_limit")
    assert all(parameter.default is None for parameter in explicit.values())
    assert forwarded == ["pypots.forecasting.lifts.model.LIFTS"], forwarded


def _data(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "X": rng.normal(size=(32, 12, 2)).astype("float32"),
        "X_pred": rng.normal(size=(32, 4, 2)).astype("float32"),
    }


def _model(**kwargs):
    return DLinear(
        n_steps=12,
        n_features=2,
        n_pred_steps=4,
        n_pred_features=2,
        moving_avg_window_size=3,
        individual=True,
        epochs=5,
        batch_size=8,
        device="cpu",
        **kwargs,
    )


def test_training_stops_after_the_epoch_in_which_the_limit_is_reached(monkeypatch):
    clock = iter(range(0, 1000, 7))  # every reading advances the clock by 7 seconds
    monkeypatch.setattr("pypots.base.time.monotonic", lambda: next(clock))
    model = _model(training_time_limit=10)
    model.fit(_data(), _data(1))
    assert model.training_time_exceeded
    assert model.best_epoch in (1, 2)
    assert model.predict(_data(2))["forecasting"].shape == (32, 4, 2)


def test_no_limit_by_default():
    model = _model()
    model.fit(_data(), _data(1))
    assert model.training_time_limit is None and not model.training_time_exceeded


def test_expired_backtest_budget_does_not_start_an_epoch():
    model = _model(training_time_limit=1)
    epochs = []
    model._backtest_budget_remaining = lambda: 0.0
    model._epoch_callback = epochs.append
    with pytest.raises(ValueError):
        model.fit(_data(), _data(1))
    assert epochs == []
    assert model.training_time_exceeded


@pytest.mark.parametrize("value", [0, -5, 1.5, True, "10"])
def test_invalid_limits_are_rejected(value):
    with pytest.raises(ValueError, match="training_time_limit"):
        _model(training_time_limit=value)

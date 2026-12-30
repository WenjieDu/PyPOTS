"""One epoch cap, one patience and one device choice for every backtest."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from inspect import signature

import numpy as np
import pytest

from pypots.forecasting.backtest import candidates
from pypots.model_registry import get_model_class


def _imputation(overrides, cap):
    from pypots.imputation.backtest.candidates import candidate_config

    return candidate_config("SAITS", get_model_class("imputation", "SAITS"), np.zeros((40, 12, 2)), overrides, cap)


def _detection(overrides, cap):
    from pypots.anomaly_detection.backtest.candidates import _config

    return _config("DLinear", get_model_class("anomaly_detection", "DLinear"), np.zeros((40, 32, 2)), overrides, cap)


def _samples(task, name):
    def config(overrides, cap):
        from pypots.sample_backtest.candidates import model_config

        labelled = task == "classification"
        plan = {"classes": [0, 1] if labelled else [], "n_clusters": None if labelled else 2}
        return model_config(get_model_class(task, name), task, name, np.zeros((40, 12, 2)), plan, overrides, cap)

    return config


@pytest.mark.parametrize(
    "config",
    [_imputation, _detection, _samples("classification", "BRITS"), _samples("clustering", "CRLI")],
    ids=["imputation", "anomaly_detection", "classification", "clustering"],
)
def test_training_stops_after_ten_epochs_without_improvement(config):
    limits = {
        (cap, *override): config(dict(override), cap) for cap in (100, 3) for override in ((), (("patience", 5),))
    }
    assert {key: (value["epochs"], value["patience"]) for key, value in limits.items()} == {
        (100,): (100, 10),
        (100, ("patience", 5)): (100, 5),
        (3,): (3, 3),
        (3, ("patience", 5)): (3, 3),
    }
    assert config({"patience": None}, 100)["patience"] is None


def test_the_cap_and_the_device_are_the_same_in_every_backtest():
    from pypots.anomaly_detection.backtest import select as detect
    from pypots.imputation.backtest import select as impute
    from pypots.sample_backtest import select as samples

    for select in (detect, impute, samples):
        defaults = {name: signature(select).parameters[name].default for name in ("max_epochs", "device")}
        assert defaults == {"max_epochs": 100, "device": None}


def test_an_accelerator_is_used_when_there_is_one(monkeypatch):
    monkeypatch.setattr(candidates, "get_available_device_type", lambda: "cuda")
    assert candidates.training_device(None) == "cuda"
    assert candidates.training_device("cpu") == "cpu"  # a stated device is never replaced

"""Check that the imputation and anomaly detection backtests can train these models without --configs."""

import numpy as np
import pytest

from pypots.anomaly_detection.backtest.candidates import _config as detector_config
from pypots.cli.utils import list_available_models
from pypots.cli.workflows.model_registry import get_model_class
from pypots.imputation.backtest.candidates import build_model
from pypots.imputation.backtest.candidates import candidate_config as imputer_config

CONFIGS = {"imputation": imputer_config, "anomaly_detection": detector_config}
# Each detector is also an imputer, so one list covers both tasks.
MODELS = list_available_models("anomaly_detection")["anomaly_detection"]
# These architectures halve the window, so no setting fits an odd number of steps.
EVEN_WINDOW_ONLY = ("Reformer", "SCINet", "TimeMixerPP")


def _build(task, name, windows):
    cls = get_model_class(task, name)
    return build_model(cls, CONFIGS[task](name, cls, windows, {}, 1), "cpu", seed=42)


@pytest.mark.parametrize("task", CONFIGS)
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(
    "steps,features", [(4, 1), (24, 1), (25, 3), (96, 11), (100, 1), pytest.param(512, 3, marks=pytest.mark.slow)]
)
def test_models_train_with_recommended_settings(task, name, steps, features):
    if steps % 2 and name in EVEN_WINDOW_ONLY:
        pytest.skip(f"{name} needs an even window")
    windows = np.random.default_rng(42).normal(size=(4, steps, features)).astype("float32")
    observed = windows.copy()
    observed[:, 1, 0] = np.nan
    model = _build(task, name, observed)
    model.fit({"X": observed}, {"X": observed, "X_ori": windows})
    if task == "imputation":
        assert np.isfinite(model.predict({"X": observed})["imputation"]).all()
    else:
        assert np.isfinite(model.predict({"X": windows}, return_scores=True)["anomaly_score"]).all()


@pytest.mark.parametrize("name", EVEN_WINDOW_ONLY)
def test_an_odd_window_is_refused_with_its_reason(name):
    with pytest.raises(Exception, match=r"Sequence length \(25\) needs to be divisible"):
        _build("imputation", name, np.zeros((4, 25, 1), dtype="float32"))

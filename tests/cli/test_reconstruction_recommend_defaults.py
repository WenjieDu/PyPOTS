"""Check that the backtests can train every model they admit without --configs, unless it is pretrained."""

import numpy as np
import pytest

from pypots.anomaly_detection.backtest.candidates import _config as detector_config
from pypots.cli.utils import list_available_models
from pypots.cli.workflows.model_registry import get_model_class
from pypots.imputation.backtest.candidates import IneligibleImputer, build_model, model_class
from pypots.imputation.backtest.candidates import candidate_config as imputer_config
from pypots.sample_backtest.candidates import IneligibleSampleCandidate, neural_class
from pypots.sample_backtest.candidates import model_config as classifier_config
from pypots.utils.artifact_registry import _PRETRAINED

ADMISSION = {
    "imputation": model_class,
    "anomaly_detection": lambda name: get_model_class("anomaly_detection", name),
    "classification": lambda name: neural_class("classification", name),
}
CLASSES = {"classes": [0, 1], "n_clusters": None}
# These architectures halve the window, so no setting fits an odd number of steps.
EVEN_WINDOW_ONLY = ("Reformer", "RevIN_SCINet", "SCINet", "TimeMixerPP")
SIZES = [(4, 1), (24, 1), (25, 3), (96, 11), (100, 1), pytest.param(512, 3, marks=pytest.mark.slow)]


def _admitted():
    """Every model that a backtest admits, so that a new one without settings fails here."""
    for task, admit in ADMISSION.items():
        for name in list_available_models(task)[task]:
            try:
                admit(name)
            except (IneligibleImputer, IneligibleSampleCandidate):
                continue
            yield task, name


TRAINED = [(task, name) for task, name in _admitted() if name not in _PRETRAINED]


def _config(task, name, windows):
    cls = get_model_class(task, name)
    if task == "classification":
        return classifier_config(cls, task, name, windows, CLASSES, {}, 1)
    return {"imputation": imputer_config, "anomaly_detection": detector_config}[task](name, cls, windows, {}, 1)


def _build(task, name, windows):
    return build_model(get_model_class(task, name), _config(task, name, windows), "cpu", seed=42)


@pytest.mark.parametrize("task,name", TRAINED)
@pytest.mark.parametrize("steps,features", SIZES)
def test_models_train_with_recommended_settings(task, name, steps, features):
    if steps % 2 and name in EVEN_WINDOW_ONLY:
        pytest.skip(f"{name} needs an even window")
    windows = np.random.default_rng(42).normal(size=(4, steps, features)).astype("float32")
    observed = windows.copy()
    observed[:, 1, 0] = np.nan
    model = _build(task, name, observed)
    if task == "classification":
        labelled = {"X": observed, "y": np.array([0, 1, 0, 1])}
        model.fit(labelled, labelled)
        output, shape = model.predict({"X": observed})["classification_proba"], (4, 2)
    else:
        model.fit({"X": observed}, {"X": observed, "X_ori": windows})
        if task == "imputation":
            output, shape = model.predict({"X": observed})["imputation"], windows.shape
        else:
            output = model.predict({"X": windows}, return_scores=True)["anomaly_score"]
            shape = output.shape
    assert output.shape == shape
    assert np.isfinite(output).all()


@pytest.mark.parametrize("task,name", TRAINED)
def test_models_build_for_many_features(task, name):
    _build(task, name, np.zeros((4, 48, 60), dtype="float32"))


@pytest.mark.parametrize("name", EVEN_WINDOW_ONLY)
def test_an_odd_window_is_refused_with_its_reason(name):
    with pytest.raises(Exception, match=r"Sequence length \(25\) needs to be divisible"):
        _build("imputation", name, np.zeros((4, 25, 1), dtype="float32"))


@pytest.mark.parametrize(
    "name,choice", [("GPT4TS", "train_gpt_mlp"), ("MOMENT", "transformer_backbone"), ("TimeLLM", "llm_model_type")]
)
def test_a_pretrained_model_leaves_its_weights_to_the_user(name, choice):
    with pytest.raises(ValueError, match=f"{name} loads pretrained weights .*{choice}") as caught:
        _config("imputation", name, np.zeros((4, 48, 3), dtype="float32"))
    assert "weights are downloaded" in caught.value.fix and caught.value.requires_approval


@pytest.mark.parametrize("task", ["imputation", "anomaly_detection"])
@pytest.mark.parametrize(
    "steps,expected",
    [(3, 1), (6, 3), (7, [7]), (12, [7, 12]), (14, [7, 12, 14]), (24, [7, 12, 14, 24]), (48, [7, 12, 14, 24, 48])],
)
def test_fedformer_recommends_paper_windows_that_fit(task, steps, expected):
    config = _config(task, "FEDformer", np.zeros((4, steps, 3), dtype="float32"))
    assert config["moving_avg_window_size"] == expected

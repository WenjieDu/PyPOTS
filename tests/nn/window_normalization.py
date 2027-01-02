"""One option normalizes the input window in every imputer, forecaster and anomaly detector."""

# License: BSD-3-Clause

import inspect
import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from pypots.anomaly_detection.backtest.candidates import _config as detector_config
from pypots.forecasting.backtest.candidates import build_candidate, forecast_config, forecast_properties
from pypots.forecasting.backtest.configuration import _candidate_config
from pypots.forecasting.backtest.inputs import resolve_forecast_inputs
from pypots.forecasting.backtest.tuning import trial_config
from pypots.imputation.backtest.candidates import build_model, candidate_config
from pypots.model_recommendation import recommend_hyperparams
from pypots.nn.functional.normalization import _STATISTICS, _normalize_inputs
from pypots.utils._model_registry import get_model_class, list_available_models

OPTION = "apply_nonstationary_norm"
TASKS = ("imputation", "forecasting", "anomaly_detection")
OWN_CODE = {
    *("FITS", "FiLM", "Koopa", "ModernTCN", "PatchTST", "TEFN", "TSLANet", "TimeMixer", "TimeMixerPP", "TimesNet"),
}
# Normalization is part of these methods or of their pretraining, or they are no neural networks. The statistics of the
# window would reveal what LIFTS must predict in training.
WITHOUT = {
    *("NonstationaryTransformer", "RevIN_SCINet", "MOMENT", "TimeLLM", "GPT4TS", "TSICL", "LIFTS"),
    *("Mean", "Median", "LOCF", "Lerp", "TRMF", "PMSI", "BTTF"),
}
MODELS = [(task, name) for task in TASKS for name in list_available_models(task)[task]]
CONFIGURABLE = [(task, name) for task, name in MODELS if name not in WITHOUT]

_CSDI = {
    "n_layers": 1,
    "n_heads": 2,
    "n_channels": 8,
    "d_time_embedding": 8,
    "d_feature_embedding": 4,
    "d_diffusion_embedding": 8,
    "n_diffusion_steps": 5,
}
# Options that the recommended settings leave open.
SMALL = {
    "CSDI": _CSDI,
    "CSAI": {
        "rnn_hidden_size": 8,
        "imputation_weight": 1,
        "consistency_weight": 1,
        "removal_percent": 0.1,
        "increase_factor": 0.1,
        "step_channels": 8,
    },
    "GPVAE": {"latent_size": 4},
    "TOTEM": {
        "d_block_hidden": 8,
        "n_residual_layers": 1,
        "d_residual_hidden": 8,
        "d_embedding": 8,
        "n_embeddings": 16,
        "commitment_cost": 0.25,
        "compression_factor": 4,
    },
}


def build(task, name, X, epochs=1, **options):
    """Create a model with its recommended settings for X; a forecaster predicts all features but the last."""
    cls = get_model_class(task, name)
    options = {**SMALL.get(name, {}), **options}
    if task == "imputation":
        return build_model(cls, candidate_config(name, cls, X, options, epochs), "cpu", 1)
    if task == "anomaly_detection":
        return build_model(cls, detector_config(name, cls, X, options, epochs), "cpu", 1)
    if name == "CSDI":  # no backtest candidate
        n_steps, n_features = X.shape[1:]
        return cls(n_steps, n_features, 12, n_features, device="cpu", epochs=epochs, **options)
    data = {"X": X, "X_pred": np.zeros((len(X), 12, X.shape[2] - 1), "float32")}
    config = forecast_config(name, forecast_properties(data))
    config["model"].update(options)
    if name == "TimeMixerPP":  # the branch whose output holds the targets only
        config["model"]["channel_independence"] = False
    return build_candidate(name, config, data, "cpu", 1, epochs)


@pytest.mark.parametrize("task, name", MODELS)
def test_every_model_has_the_same_option_and_default(task, name):
    parameters = inspect.signature(get_model_class(task, name)).parameters
    if name in WITHOUT:
        assert OPTION not in parameters
        return
    assert parameters[OPTION].default is False
    # only the models whose authors normalize are recommended to do so
    assert recommend_hyperparams(task, name, 48, 3, 32)["model"].get(OPTION, False) is (name in OWN_CODE)

    X = np.zeros((4, 48, 3), "float32")
    for enabled in (False, True):
        model = build(task, name, X, **{OPTION: enabled})
        hooks = len(model.model._forward_pre_hooks), len(model.model._forward_hooks)
        assert hooks == ((1, 1) if enabled and name not in OWN_CODE else (0, 0))
        # a saved file must tell its setting
        assert model._artifact_constructor["config"][OPTION] is enabled


def _inputs(layout):
    torch.manual_seed(0)
    truth = 100 + 5 * torch.randn(4, 12, 3)
    visible = (torch.rand_like(truth) > 0.4).float()
    visible[0, :, 0] = 0  # no observation
    visible[1, :, 0] = 0
    visible[1, 3, 0] = 1  # one observation
    truth[2, :, 0] = 7  # constant
    hidden = (1 - visible) * (torch.rand_like(truth) > 0.5)
    X, X_ori = truth * visible, truth * (visible + hidden)
    if layout == "CSDI":
        swapped = {"X_ori": X_ori, "indicating_mask": hidden, "cond_mask": visible}
        return {key: value.transpose(1, 2) for key, value in swapped.items()}
    if layout == "forecasting":
        future = {"X_pred": truth[:, :5, :2], "X_pred_missing_mask": torch.ones(4, 5, 2)}
        return {"X": X, "missing_mask": visible, **future}
    shared = {"X_ori": X_ori, "indicating_mask": hidden}
    if layout == "plain":
        last = {"X_filledLOCF": X + 1, "empirical_mean": torch.full((4, 3), 100.0)}
        return {"X": X, "missing_mask": visible, **last, **shared}
    last_obs = torch.zeros_like(X)
    for step in range(1, 12):
        last_obs[:, step] = torch.where(visible[:, step - 1] == 1, X[:, step - 1], last_obs[:, step - 1])
    forward = {"X": X, "missing_mask": visible, "last_obs": last_obs}
    return {"forward": forward, "backward": {k: v.flip(1) for k, v in forward.items() if k != "last_obs"}, **shared}


def _same(one, other):
    if isinstance(one, dict):
        return one.keys() == other.keys() and all(_same(one[key], other[key]) for key in one)
    return torch.equal(one, other)


def test_the_statistics_are_those_of_the_visible_values():
    # the visible values 1, 2, 4 and 5 have the mean 12 / 4 = 3 and the variance (4 + 1 + 1 + 4) / 4 = 2.5
    X = torch.tensor([1.0, 2.0, 0.0, 4.0, 5.0]).reshape(1, 5, 1)
    visible = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0]).reshape(1, 5, 1)
    (scaled,) = _normalize_inputs(None, ({"X": X, "missing_mask": visible},))
    _, _, means, stdev = scaled[_STATISTICS]
    assert means.item() == pytest.approx(3)
    assert stdev.item() == pytest.approx(2.5**0.5)
    assert scaled["X"].flatten().tolist() == pytest.approx([x / 2.5**0.5 for x in (-2, -1, 0, 1, 2)])


@pytest.mark.parametrize("layout", ["plain", "nested", "CSDI", "forecasting"])
def test_hidden_values_stay_out_of_the_statistics(layout):
    inputs = _inputs(layout)
    given = deepcopy(inputs)
    (scaled,) = _normalize_inputs(None, (inputs,))
    assert _same(inputs, given)

    _, visible, means, stdev = scaled[_STATISTICS]
    assert torch.isfinite(means).all() and torch.isfinite(stdev).all()
    assert (stdev[:3, 0, 0] == 1).all()  # nothing to divide by

    changed = deepcopy(inputs)
    if layout == "forecasting":
        changed["X_pred"] += 1000
        torch.testing.assert_close(scaled["X_pred"] * stdev[..., :2] + means[..., :2], inputs["X_pred"])
    else:
        changed["X_ori"] += 1000 * inputs["indicating_mask"]
        known = inputs["indicating_mask"] + (visible.transpose(1, 2) if layout == "CSDI" else visible)
        assert (scaled["X_ori"][known == 0] == 0).all()
        assert scaled["X_ori"][1:].abs().max() < 20  # the first window has a feature without statistics
    (other,) = _normalize_inputs(None, (changed,))
    assert torch.equal(other[_STATISTICS][2], means) and torch.equal(other[_STATISTICS][3], stdev)

    if layout == "plain":
        torch.testing.assert_close(scaled["empirical_mean"] * stdev[:, 0] + means[:, 0], inputs["empirical_mean"])
    if layout == "nested":
        forward = scaled["forward"]
        assert torch.equal(scaled["backward"]["X"], forward["X"].flip(1))
        carried = torch.zeros_like(forward["X"])
        for step in range(1, 12):
            seen = visible[:, step - 1] == 1
            carried[:, step] = torch.where(seen, forward["X"][:, step - 1], carried[:, step - 1])
        assert torch.equal(forward["last_obs"], carried)


@pytest.mark.parametrize(
    "task, name",
    [("imputation", n) for n in ("BRITS", "MRNN", "USGAN", "GRUD", "CSAI", "CSDI", "GPVAE", "TOTEM", "SAITS")]
    + [("forecasting", n) for n in ("CSDI", "DLinear", "TimeMixer")]
    + [("anomaly_detection", "SAITS")],
)
def test_fit_and_predict_at_the_level_of_the_data(task, name):
    rng = np.random.default_rng(0)
    truth = (100 + rng.normal(size=(24, 28, 3))).astype("float32")
    X = truth.copy()
    X[rng.random(X.shape) < 0.2] = np.nan
    X[0, :, 0] = np.nan
    X[1, 1:, 0] = np.nan
    options = {"batch_size": 8, OPTION: True}
    if task == "forecasting":
        future = X[:, 16:, : 3 if name == "CSDI" else 2]
        train, val = ({"X": X[part, :16], "X_pred": future[part]} for part in (slice(16), slice(16, None)))
    else:
        train = {"X": X[:16, :16]}
        val = {"X": X[16:, :16], "X_ori": truth[16:, :16]}
    model = build(task, name, train["X"], epochs=2, **options)
    model.fit(train, val)
    test = {"X": train["X"]}
    output = model.predict(test, return_scores=True) if task == "anomaly_detection" else model.predict(test)
    others = {"anomaly_score", "anomaly_valid_mask", "combining_weights"}
    for key, values in output.items():
        if key in others or key.endswith("attn_weights"):
            continue
        values = np.asarray(values)
        assert np.isfinite(values).all(), key
        # nothing tells the level of the first window, which has a feature without observations
        assert np.abs(values[1:] - 100).max() < 40, key
        if key in ("imputation", "imputation_samples"):
            given = np.broadcast_to(test["X"] if values.ndim == 3 else test["X"][:, None], values.shape)
            observed = np.isfinite(given)
            np.testing.assert_array_equal(values[observed], given[observed])


def test_the_former_name_of_the_option():
    X = np.zeros((4, 48, 3), "float32")
    for name in ("TimeMixer", "TimeMixerPP"):
        for options, enabled in (
            ({"use_norm": True, OPTION: False}, True),
            ({"use_norm": True, OPTION: True}, True),
            ({"use_norm": False, OPTION: False}, False),
            ({OPTION: True}, True),
        ):
            model = build("forecasting", name, X, **options)
            assert model.apply_nonstationary_norm is model.model.model.use_norm is enabled
            assert model.use_norm is enabled  # a public attribute in PyPOTS 2.1
        with pytest.raises(ValueError, match="use_norm=False contradicts apply_nonstationary_norm=True"):
            build("forecasting", name, X, use_norm=False, **{OPTION: True})


@pytest.mark.parametrize("name", ["TimeMixer", "TimeMixerPP"])
@pytest.mark.parametrize("section", ["model", "training"])
def test_the_former_name_in_a_backtest_override_replaces_the_recommended_value(tmp_path, name, section):
    data = {"X": np.zeros((4, 48, 3), "float32"), "X_pred": np.zeros((4, 12, 2), "float32")}
    path = tmp_path / f"{name}.json"
    properties = {"full": forecast_properties(data)}

    def candidate(override):
        path.write_text(json.dumps(override))
        config = _candidate_config(name, "full", properties, [path], "cpu")
        return build_candidate(name, config, data, "cpu", 1, 1)

    assert candidate({}).use_norm is True  # recommended
    assert candidate({section: {"use_norm": None}}).use_norm is True
    model = candidate({section: {"use_norm": False}})
    assert model.apply_nonstationary_norm is model.model.model.use_norm is False
    with pytest.raises(ValueError, match="use_norm=False contradicts"):
        candidate({section: {OPTION: True, "use_norm": False}})


@pytest.mark.parametrize("name", ["TimeMixer", "TimeMixerPP"])
def test_mixer_override_precedence_and_search(tmp_path, name):
    from optuna.trial import FixedTrial

    data = {"X": np.zeros((4, 48, 3), "float32"), "X_pred": np.zeros((4, 12, 2), "float32")}
    properties = {"full": forecast_properties(data)}

    def check(config, enabled):
        mode = resolve_forecast_inputs(name, config)["input_missingness"]
        assert mode == ("normalization_only" if enabled else "ignored")
        assert build_candidate(name, config, data, "cpu", 1, 1).use_norm is enabled

    paths = [tmp_path / f"{name}.json", tmp_path / f"{name}.full.json"]
    for section, common, variant, enabled in (
        ("model", {"use_norm": True}, {OPTION: False}, False),
        ("model", {"use_norm": False}, {OPTION: True}, True),
        ("training", {OPTION: True}, {"use_norm": False}, False),
        ("model", {"use_norm": True}, {"use_norm": None}, True),
    ):
        for path, options in zip(paths, (common, variant)):
            path.write_text(json.dumps({section: options}))
        check(_candidate_config(name, "full", properties, paths, "cpu"), enabled)

    anchor = _candidate_config(name, "full", properties, [], "cpu")
    space = {"use_norm": {"type": "categorical", "choices": [False, True]}}
    for enabled in (False, True):
        trial = FixedTrial({"use_norm": enabled})
        check(trial_config(trial, space, anchor), enabled)
        assert trial.params == {"use_norm": enabled}

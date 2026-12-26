"""Files of PyPOTS 2.1 and earlier load only where the model still computes the same."""

import pytest
import torch

from pypots.imputation import Reformer
from pypots.utils._model_registry import get_model_class
from pypots.utils.released_models import RETRAIN, RETRAIN_WITH
from pypots.utils.tsa_cli_core import from_error
from tests.cli.test_tsa_cli_reasons import REGISTRY, assert_produced

COMMON = {"n_steps": 8, "n_features": 2, "n_layers": 1, "d_model": 8, "d_ffn": 8, "device": "cpu", "verbose": False}


def timesnet(task, norm):
    horizon = {"n_pred_steps": 2, "n_pred_features": 2} if task == "forecasting" else {}
    model_class = get_model_class(task, "TimesNet")
    return model_class(top_k=1, n_kernels=1, apply_nonstationary_norm=norm, **COMMON, **horizon)


def old_file(model, path, **recorded):
    """Save MODEL as PyPOTS 2.1 did."""
    torch.save({"model_state_dict": model.model.state_dict(), "pypots_version": "2.1", **recorded}, path)
    return str(path)


def refused(model, path, variant, **details):
    with pytest.raises(ValueError) as raised:
        model.load(path, trusted_legacy=True)
    diagnostic = from_error(raised.value, "pypots-cli")
    assert_produced(diagnostic, REGISTRY, "MODEL_COMPUTATION_CHANGED", variant, details=details or None)
    return str(raised.value)


def test_every_listed_model_exists():
    for task, name in [*((task, name) for task, names in RETRAIN.items() for name in names), *RETRAIN_WITH]:
        assert get_model_class(task, name).__name__ == name


def test_a_corrected_model_refuses_its_old_weights(tmp_path):
    model = Reformer(n_heads=1, bucket_size=4, n_hashes=1, causal=False, **COMMON)
    message = refused(model, old_file(model, tmp_path / "old.pypots"), "retrain")
    assert message.endswith("Train Reformer again, or use this file with PyPOTS 2.1.")
    torch.save(model.model, tmp_path / "module.pypots")  # the format before 0.13
    refused(model, str(tmp_path / "module.pypots"), "retrain")


def test_an_old_file_needs_the_setting_of_its_training(tmp_path, monkeypatch):
    trained = timesnet("forecasting", False)
    recorded = {"hyperparameters": {"apply_nonstationary_norm": False}}
    path = old_file(trained, tmp_path / "old.pypots", **recorded)
    message = refused(timesnet("forecasting", True), path, "settings", parameter="apply_nonstationary_norm")
    assert "Create TimesNet with apply_nonstationary_norm=False" in message
    model = timesnet("forecasting", False)
    model.load(path, trusted_legacy=True)
    state = trained.model.state_dict()
    assert all(torch.equal(value, state[key]) for key, value in model.model.state_dict().items())

    warnings = []
    monkeypatch.setattr("pypots.utils.released_models.logger.warning", warnings.append)
    timesnet("forecasting", True).load(old_file(trained, tmp_path / "silent.pypots"), trusted_legacy=True)
    assert "does not say whether TimesNet was trained with apply_nonstationary_norm" in "\n".join(warnings)


def test_a_model_corrected_under_one_setting_loads_without_it(tmp_path):
    path = old_file(timesnet("imputation", False), tmp_path / "old.pypots")
    timesnet("imputation", False).load(path, trusted_legacy=True)
    message = refused(timesnet("imputation", True), path, "retrain")
    assert "If it was trained with apply_nonstationary_norm=False, create TimesNet with that" in message


def test_another_shape_in_an_old_file_names_the_likely_cause(tmp_path):
    path = old_file(timesnet("forecasting", True), tmp_path / "old.pypots")
    model = get_model_class("forecasting", "TimesNet")(
        top_k=1, n_kernels=1, n_pred_steps=2, n_pred_features=2, **{**COMMON, "d_model": 4}
    )
    with pytest.raises(
        ValueError, match="file is complete, TimesNet has changed since then and has to be trained again"
    ):
        model.load(path, trusted_legacy=True)


def test_an_old_file_must_hold_every_weight(tmp_path):
    model = timesnet("forecasting", True)
    state = model.model.state_dict()
    first = next(iter(state))
    torch.save(
        {"model_state_dict": {key: value for key, value in state.items() if key != first}}, tmp_path / "old.pypots"
    )
    with pytest.raises(ValueError, match=f"lacks 1 of the model's weights, such as {first}.*has to be trained again"):
        model.load(str(tmp_path / "old.pypots"), trusted_legacy=True)


SAITS = {"n_heads": 1, "d_k": 8, "d_v": 8, **COMMON}
LIFTS = {"n_inner_layers": 1, "n_heads": 1, **COMMON}
MIXER = {"n_pred_steps": 2, "n_pred_features": 2, "term": "short", "top_k": 1, "downsampling_layers": 1, **COMMON}


@pytest.mark.parametrize(
    "task, name, params",
    [
        ("imputation", "SAITS", SAITS),
        ("imputation", "LIFTS", LIFTS),
        ("imputation", "TimesNet", {"top_k": 1, "n_kernels": 1, **COMMON}),
        ("anomaly_detection", "SAITS", {"anomaly_rate": 0.1, **SAITS}),
        ("forecasting", "LIFTS", {"n_pred_steps": 2, **LIFTS}),
        ("forecasting", "TimeMixer", MIXER),
    ],
)
@pytest.mark.parametrize("trained", [True, False])
def test_a_file_needs_the_window_normalization_of_its_training(tmp_path, task, name, params, trained):
    model_class, option = get_model_class(task, name), "apply_nonstationary_norm"
    path = str(tmp_path / "model.pypots")
    model_class(**params, **{option: trained}).save(path)
    model_class(**params, **{option: trained}).load(path)
    message = refused(model_class(**params, **{option: not trained}), path, "settings", parameter=option)
    assert f"Create {name} with {option}={trained}" in message
    if name == "TimeMixer":  # the former name states the same setting
        model_class(**params, use_norm=trained).load(path)
        refused(model_class(**params, use_norm=not trained), path, "settings", parameter=option)
        model_class(**params, use_norm=trained).save(str(tmp_path / "former.pypots"))
        model_class(**params, **{option: trained}).load(str(tmp_path / "former.pypots"))


def test_a_model_that_could_not_normalize_refuses_its_old_file_with_the_option(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr("pypots.utils.released_models.logger.warning", warnings.append)
    model_class = get_model_class("imputation", "SAITS")
    path = old_file(model_class(**SAITS), tmp_path / "old.pypots")
    model_class(**SAITS).load(path, trusted_legacy=True)
    refused(model_class(**SAITS, apply_nonstationary_norm=True), path, "settings", parameter="apply_nonstationary_norm")
    timesnet("forecasting", False).load(
        old_file(timesnet("forecasting", False), tmp_path / "silent.pypots"), trusted_legacy=True
    )
    assert "does not say" not in "\n".join(warnings)  # the default of PyPOTS 2.1

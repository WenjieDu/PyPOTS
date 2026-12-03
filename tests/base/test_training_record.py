"""Training lifecycle, TensorBoard and selection regressions."""

# License: BSD-3-Clause

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import optuna
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader

import pypots
from pypots.clustering import CRLI, VaDER
from pypots.imputation import LIFTS, SAITS, USGAN

_MODELS = {
    SAITS: {"n_layers": 1, "d_model": 4, "n_heads": 1, "d_k": 4, "d_v": 4, "d_ffn": 8},
    USGAN: {"rnn_hidden_size": 4, "G_steps": 2},
    CRLI: {"n_clusters": 2, "n_generator_layers": 1, "rnn_hidden_size": 4, "D_steps": 2},
    VaDER: {"n_clusters": 2, "rnn_hidden_size": 4, "d_mu_stddev": 2, "pretrain_epochs": 1},
    LIFTS: {"d_model": 4, "d_latent": 2, "d_ffn": 8, "n_heads": 1, "n_layers": 1, "n_inner_layers": 1},
}


def _data():
    x_ori = np.random.default_rng(4242).normal(size=(6, 4, 2)).astype(np.float32)
    x = x_ori.copy()
    x[:, 0, 1] = np.nan
    return {"X": x, "X_ori": x_ori}


def _build(cls, **overrides):
    torch.manual_seed(123)
    np.random.seed(123)
    params = {"n_steps": 4, "n_features": 2, "device": "cpu", "verbose": False, "epochs": 2, "batch_size": 2}
    return cls(**(params | _MODELS[cls] | overrides))


_BASELINE = json.loads(Path(__file__).with_name("fixtures").joinpath("training_16dc761a.json").read_text())
# PyTorch version the baseline values were recorded with.
_BASELINE_TORCH_VERSION = "2.15.0"


@pytest.mark.parametrize("cls", _MODELS)
@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("writer", [False, True])
def test_epoch_and_tensorboard_baseline(tmp_path, cls, validate, writer):
    model = _build(cls, saving_path=str(tmp_path) if writer else None, model_saving_strategy=None)
    model.fit(_data(), _data() if validate else None)
    expected = _BASELINE[f"{cls.__name__}/{validate}"]
    files = list(tmp_path.rglob("events.out.tfevents.*"))
    if writer:
        (file,) = files
        event = EventAccumulator(str(file)).Reload()
        steps = {tag: [sample.step for sample in event.Scalars(tag)] for tag in event.Tags()["scalars"]}
        assert steps == expected["steps"]
    else:
        assert not files
    assert model.best_epoch == expected["best_epoch"]
    for name, tensor in model.model.state_dict().items():
        best = model.best_model_dict[name]
        assert best.device.type == "cpu" and not best.requires_grad
        assert torch.equal(best, tensor)
        assert best.data_ptr() != tensor.data_ptr()
    # LIFT-S samples its training masks with PyTorch's RNG, whose stream differs across PyTorch versions, so its exact
    # value is pinned only for the version the baseline was recorded with. The other loops match on every version.
    if cls is not LIFTS or torch.__version__.split("+")[0] == _BASELINE_TORCH_VERSION:
        assert model.best_loss == pytest.approx(expected["best_loss"], rel=1e-5)
    path = tmp_path / "model.pypots"
    model.save(path)
    training = pypots.inspect_model(path)["training"]
    assert training["result"]["completed_epochs"] == model.epochs
    assert training["result"]["global_step"] == 6
    assert training["result"]["stop_reason"] == "max_epochs"
    assert training["model_selection"]["best_epoch"] == model.best_epoch
    assert training["model_selection"]["best_metric_value"] == model.best_loss
    assert training["snapshot"]["saved_epoch"] == model.best_epoch


@pytest.mark.parametrize(
    "error, stop, status, reason",
    [
        (None, None, "completed", "max_epochs"),
        (None, "early_stopping", "completed", "early_stopping"),
        (None, "time_limit", "completed", "time_limit"),
        (KeyboardInterrupt(), None, "interrupted", "user_interrupt"),
        (optuna.TrialPruned(), None, "pruned", "trial_pruned"),
        (RuntimeError("test failure"), None, "failed", "exception"),
    ],
)
def test_recorder_exit_states(error, stop, status, reason):
    from contextlib import nullcontext

    model = _build(SAITS)
    model.summary_writer = Mock()
    loader = DataLoader([0], batch_size=1)
    losses = {"loss": torch.tensor(2.0), "value": 3}
    expected_exit = pytest.raises(type(error)) if error is not None else nullcontext()
    with expected_exit, model._training_record(loader, None) as record:
        record.step(losses)
        if stop is not None:
            record.stop(stop)
        if error is not None:
            raise error
    result = model._artifact_training["result"]
    assert result["status"] == status
    assert result["stop_reason"] == reason
    if status == "failed":
        assert result["exception"] == {"type": "RuntimeError", "message": "test failure"}
    assert result["global_step"] == 1
    assert set(losses) == {"loss", "value"}
    model.summary_writer.add_scalar.assert_called_once_with("training/loss", losses["loss"], 1)
    model.summary_writer.flush.assert_called_once()


def test_hpo_records_pruned_trials(monkeypatch):
    from pypots import hpo

    monkeypatch.setattr(hpo, "_create_pruner", lambda _: optuna.pruners.ThresholdPruner(upper=-1))
    result = hpo.optimize(
        SAITS,
        task="imputation",
        fixed_params={"n_steps": 4, "n_features": 2, "epochs": 2, "device": "cpu", **_MODELS[SAITS]},
        search_space={"lr": {"type": "float", "low": 0.001, "high": 0.001}},
        train_set=_data(),
        val_set=_data(),
        pruner="median",
        n_trials=2,
    )
    assert [trial.status for trial in result.trials] == ["PRUNED", "PRUNED"]
    assert result.best_trial_number is None


@pytest.mark.parametrize("cls", [CRLI, USGAN, VaDER])
def test_custom_epoch_honors_time_limit(tmp_path, monkeypatch, cls):
    model = _build(cls, training_time_limit=1, epochs=3)
    check = model._training_time_is_up
    monkeypatch.setattr(model, "_training_time_is_up", lambda started: check(started - 1))
    model.fit(_data())
    path = tmp_path / "limited.pypots"
    model.save(path)
    training = pypots.inspect_model(path)["training"]
    assert training["result"]["completed_epochs"] == model.best_epoch == 1
    assert training["model_selection"]["best_epoch"] == 1
    assert training["result"]["stop_reason"] == "time_limit"
    assert model.training_time_exceeded


def test_lifts_syncs_reports_and_prunes_during_full_schedule(monkeypatch):
    model = _build(LIFTS, epochs=4, patience=1)
    sync = Mock(side_effect=[1.0, 8.0])
    monkeypatch.setattr(model, "_sync_epoch_loss_if_ddp", sync)
    trial = Mock()
    trial.should_prune.side_effect = [False, True]
    model.optuna_trial = trial

    with pytest.raises(optuna.TrialPruned):
        model.fit(_data(), _data())
    assert sync.call_count == 2
    assert [call.args for call in trial.report.call_args_list] == [(1.0, 1), (8.0, 2)]
    assert model.best_epoch == 2
    assert model.best_loss == 8.0
    training = model._artifact_training
    assert training["result"]["stop_reason"] == "trial_pruned"
    assert training["model_selection"]["monitor"]["split"] == "training"


def test_lifts_keeps_full_epochs_after_patience_would_expire(monkeypatch):
    model = _build(LIFTS, epochs=4, patience=1)
    monkeypatch.setattr(model, "_sync_epoch_loss_if_ddp", Mock(side_effect=[0.0, 1.0, 2.0, 3.0]))
    model.fit(_data())
    assert model.best_epoch == 2
    assert model.best_loss == 1.0
    assert model._artifact_training["result"]["completed_epochs"] == 4
    assert model._artifact_training["result"]["stop_reason"] == "max_epochs"

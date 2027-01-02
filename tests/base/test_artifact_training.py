"""Observed training lifecycle and constructor metadata regression tests."""

# License: BSD-3-Clause

import inspect
import json
from unittest.mock import patch

import numpy as np
import optuna
import pytest
import torch

import pypots
from pypots.imputation import SAITS
from pypots.optim import Adam
from pypots.optim.lr_scheduler import StepLR


def _model(**kwargs):
    config = {
        "n_steps": 4,
        "n_features": 2,
        "n_layers": 1,
        "d_model": 8,
        "n_heads": 2,
        "d_k": 4,
        "d_v": 4,
        "d_ffn": 8,
        "batch_size": 2,
        "epochs": 5,
        "patience": 2,
        "device": "cpu",
        "verbose": False,
    }
    config.update(kwargs)
    return SAITS(**config)


def _data():
    x = np.random.default_rng(123).normal(size=(4, 4, 2)).astype(np.float32)
    x[0, 1, 0] = np.nan
    return {"X": x}


@pytest.mark.parametrize("seed", [None, 0])
def test_saved_random_seed(tmp_path, monkeypatch, seed):
    from pypots.utils import random

    monkeypatch.setattr(random, "_last_seed", None)
    monkeypatch.setattr(random, "RANDOM_SEED", random.RANDOM_SEED)
    if seed is not None:
        random.set_random_seed(17)
        random.set_random_seed(seed)
    model = _model(epochs=1, patience=None)
    model.fit(_data())
    path = tmp_path / "model.pypots"
    model.save(str(path))
    assert pypots.inspect_model(path)["training"]["config"]["random_seed"] == seed


def test_constructor_captured_before_mutation(tmp_path):
    model = _model(
        d_model=12,
        optimizer=Adam(lr=0.002, lr_scheduler=StepLR(2, gamma=0.8)),
        saving_path=str(tmp_path / "private"),
        model_saving_strategy=None,
    )
    assert "n_steps" in inspect.signature(SAITS).parameters
    assert model.d_model == 8  # Constructor normalizes invalid d_model.
    model.patience = 0
    path = tmp_path / "model.pypots"
    model.save(str(path))
    meta = pypots.inspect_model(path)
    hp = meta["model"]["hyperparameters"]
    assert hp["d_model"] == 12  # Actual input, not a later mutable attribute.
    assert hp["patience"] == 2
    assert hp["optimizer"]["parameters"]["lr"] == 0.002
    assert hp["optimizer"]["parameters"]["lr_scheduler"]["parameters"]["gamma"] == 0.8
    assert "saving_path" not in hp
    assert str(tmp_path) not in json.dumps(meta)
    assert meta["training"]["result"] is None
    assert meta["model"]["restoration"]["supported"]
    restored = pypots.load_model(path)
    assert restored.d_model == model.d_model
    assert restored.optimizer.lr == 0.002
    assert restored.optimizer.lr_scheduler.gamma == 0.8


def test_early_stop_final_and_intermediate(tmp_path):
    model = _model(saving_path=str(tmp_path / "run"), model_saving_strategy="all")
    # Train with real optimizer steps; use a deterministic monitored-loss
    # sequence to make the early-stopping branch independent of RNG.
    with patch.object(model, "_sync_epoch_loss_if_ddp", side_effect=[1.0, 2.0, 3.0]):
        model.fit(_data())
    path = tmp_path / "final.pypots"
    model.save(str(path))
    final = pypots.inspect_model(path)
    run = final["training"]
    assert run["config"]["max_epochs"] == 5
    assert run["config"]["early_stopping"] == {"enabled": True, "patience": 2, "min_delta": 0}
    assert run["result"]["status"] == "completed"
    assert run["result"]["stop_reason"] == "early_stopping"
    assert run["result"]["completed_epochs"] == 3
    assert run["result"]["global_step"] == 6
    assert run["model_selection"]["monitor"]["split"] == "training"
    assert run["model_selection"]["monitor"]["mode"] == "min"
    assert run["model_selection"]["best_epoch"] == 1
    assert run["snapshot"]["saved_epoch"] == 1
    assert run["snapshot"]["is_best"]
    assert final["data"]["training_dataset"]["n_samples"] == 4
    assert final["provenance"]["training_finished_timestamp"]
    files = sorted((tmp_path / "run").rglob("SAITS_epoch*.pypots"))
    assert len(files) == 3
    for epoch, file in enumerate(files, 1):
        meta = pypots.inspect_model(file)
        assert meta["identity"]["training_run_id"] == final["identity"]["training_run_id"]
        assert meta["training"]["result"]["status"] == "in_progress"
        assert meta["training"]["result"]["stop_reason"] is None
        assert meta["training"]["snapshot"]["saved_epoch"] == epoch
        assert meta["provenance"]["training_finished_timestamp"] is None

    # Repeated training resets both the run identity and the patience.
    model.model_saving_strategy = None
    with patch.object(model, "_sync_epoch_loss_if_ddp", side_effect=[5.0, 4.0, 3.0, 2.0, 1.0]):
        model.fit(_data())
    again = tmp_path / "again.pypots"
    model.save(str(again))
    metadata = pypots.inspect_model(again)
    assert metadata["identity"]["training_run_id"] != final["identity"]["training_run_id"]
    assert metadata["training"]["result"]["completed_epochs"] == 5
    assert metadata["training"]["result"]["stop_reason"] == "max_epochs"
    assert metadata["training"]["snapshot"]["saved_epoch"] == 5


def test_interruption_and_modified_weights(tmp_path):
    model = _model()
    with patch.object(model, "_sync_epoch_loss_if_ddp", side_effect=[1.0, KeyboardInterrupt()]):
        model.fit(_data())
    path = tmp_path / "interrupted.pypots"
    model.save(str(path))
    meta = pypots.inspect_model(path)
    assert meta["training"]["result"]["status"] == "interrupted"
    assert meta["training"]["result"]["stop_reason"] == "user_interrupt"
    assert meta["training"]["result"]["completed_epochs"] == 1
    assert meta["training"]["snapshot"]["saved_epoch"] == 1
    with torch.no_grad():
        next(model.model.parameters()).add_(1)
    path2 = tmp_path / "modified.pypots"
    model.save(str(path2))
    assert pypots.inspect_model(path2)["training"]["snapshot"] is None


def test_load_invalidates_stale_run_and_records_parent(tmp_path):
    model = _model(epochs=2, patience=None)
    with patch.object(model, "_sync_epoch_loss_if_ddp", side_effect=[2.0, 1.0]):
        model.fit(_data())
    source = tmp_path / "source.pypots"
    model.save(str(source))
    artifact = pypots.inspect_model(source)
    model.load(str(source))
    target = tmp_path / "target.pypots"
    model.save(str(target))
    meta = pypots.inspect_model(target)
    assert meta["identity"]["parent_artifact_id"] == artifact["identity"]["artifact_id"]
    assert meta["identity"]["training_run_id"] is None
    assert meta["training"]["snapshot"] is None


def test_failed_run_keeps_best_snapshot(tmp_path):
    model = _model()
    with patch.object(model, "_sync_epoch_loss_if_ddp", side_effect=[1.0, RuntimeError("synthetic error")]):
        model.fit(_data())
    path = tmp_path / "failed.pypots"
    model.save(str(path))
    meta = pypots.inspect_model(path)
    assert meta["training"]["result"]["status"] == "failed"
    assert meta["training"]["result"]["stop_reason"] == "exception"
    assert meta["training"]["snapshot"]["saved_epoch"] == 1


def test_validation_monitor_and_best_saving(tmp_path):
    from pypots.nn.modules.loss import MSE

    model = _model(saving_path=str(tmp_path / "best"), model_saving_strategy="best", validation_metric=MSE)
    val = _data()
    val["X_ori"] = np.nan_to_num(val["X"], nan=0.0)
    with patch.object(model, "_sync_epoch_loss_if_ddp", side_effect=[1.0, 2.0, 3.0]):
        model.fit(_data(), val)
    files = list((tmp_path / "best").rglob("SAITS.pypots"))
    assert len(files) == 1
    training = pypots.inspect_model(files[0])["training"]
    assert training["model_selection"]["monitor"] == {"split": "validation", "metric": "MSE", "mode": "min"}
    assert training["result"]["completed_epochs"] == 3
    assert training["snapshot"]["saved_epoch"] == 1
    assert training["snapshot"]["metrics"]["validation_metric"] is not None


def test_better_saving_and_pruning(tmp_path):
    class Trial:
        def report(self, value, step):
            self.step = step

        def should_prune(self):
            return self.step == 2

    model = _model(saving_path=str(tmp_path / "better"), model_saving_strategy="better")
    model.optuna_trial = Trial()
    with (
        patch.object(model, "_sync_epoch_loss_if_ddp", side_effect=[1.0, 2.0]),
        pytest.raises(optuna.TrialPruned),
    ):
        model.fit(_data())
    files = list((tmp_path / "better").rglob("SAITS_epoch*.pypots"))
    assert len(files) == 1
    intermediate = pypots.inspect_model(files[0])
    assert intermediate["training"]["result"]["status"] == "in_progress"
    final = tmp_path / "pruned.pypots"
    model.save(str(final))
    training = pypots.inspect_model(final)["training"]
    assert training["result"]["status"] == "pruned"
    assert training["result"]["stop_reason"] == "trial_pruned"
    assert training["model_selection"]["best_epoch"] == 1
    assert training["snapshot"] is None


def test_partial_llm_state_retains_trainable_backbone_weights():
    from pypots.forecasting import GPT4TS as ForecastGPT4TS
    from pypots.forecasting import TimeLLM as ForecastTimeLLM
    from pypots.imputation import GPT4TS, TimeLLM

    for cls, backbone_name in (
        (GPT4TS, "gpt2"),
        (ForecastGPT4TS, "gpt2"),
        (TimeLLM, "llm_model"),
        (ForecastTimeLLM, "llm_model"),
    ):
        # No download: exercise the real checkpoint override on a small,
        # structurally equivalent module containing both frozen/trainable state.
        wrapper = cls.__new__(cls)
        wrapper.model = torch.nn.Module()
        wrapper.model.backbone = torch.nn.Module()
        external = torch.nn.Linear(2, 2)
        external.weight.requires_grad_(False)
        external.register_buffer("persistent_buffer", torch.ones(1))
        setattr(wrapper.model.backbone, backbone_name, external)
        wrapper.model.backbone.llm_projection = torch.nn.Linear(2, 2)
        saved = wrapper._organize_content_to_save()["model_state_dict"]
        prefix = f"backbone.{backbone_name}."
        assert prefix + "weight" not in saved
        assert prefix + "bias" in saved
        assert prefix + "persistent_buffer" in saved
        assert "backbone.llm_projection.weight" in saved
        assert saved._metadata == wrapper.model.state_dict()._metadata


def test_time_limit_records_the_observed_end_of_training(tmp_path):
    model = _model(training_time_limit=1)
    with patch.object(model, "_training_time_is_up", return_value=True):
        model.fit(_data())
    path = tmp_path / "timed.pypots"
    model.save(path)
    training = pypots.inspect_model(path)["training"]
    assert model.training_time_exceeded
    assert training["config"]["training_time_limit"] == 1
    assert training["result"]["stop_reason"] == "time_limit"
    assert training["result"]["completed_epochs"] == 1
    assert training["snapshot"]["saved_epoch"] == 1


def test_native_numpy_metric_serializes_without_mocking(tmp_path):
    model = _model(epochs=1, patience=None)
    model.fit(_data())
    path = tmp_path / "native.pypots"
    model.save(str(path))
    training = pypots.inspect_model(path)["training"]
    assert training["snapshot"]["is_best"] is True
    assert training["result"]["completed_epochs"] == 1
    assert type(training["snapshot"]["metrics"]["selection_metric"]) is float


def test_path_object_as_saving_path(tmp_path):
    model = _model(saving_path=tmp_path / "run", epochs=1, patience=None)
    model.fit(_data())
    files = list((tmp_path / "run").rglob("SAITS.pypots"))
    assert len(files) == 1
    assert list((tmp_path / "run").rglob("events.out.tfevents.*"))  # the TensorBoard log
    restored = pypots.load_model(files[0])
    np.testing.assert_array_equal(restored.impute(_data()), model.impute(_data()))

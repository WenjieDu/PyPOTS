"""Contract and edge-case tests for the LIFTS imputer (no external datasets)."""

# Created by Sanyou Wu <sw4180@cumc.columbia.edu>
# License: BSD-3-Clause

import h5py
import numpy as np
import pytest
import torch

from pypots.base import BaseModel
from pypots.forecasting import LIFTS as LIFTSForecaster
from pypots.imputation import LIFTS
from pypots.nn.modules.lifts import BackboneLIFTS
from pypots.utils.model_artifact import load_model

pytestmark = pytest.mark.xdist_group(name="imputation-lifts")


def make_model(**kwargs):
    return LIFTS(
        n_steps=4,
        n_features=3,
        d_latent=2,
        d_model=8,
        n_heads=2,
        d_ffn=16,
        n_layers=1,
        n_inner_layers=1,
        epochs=1,
        batch_size=2,
        device="cpu",
        verbose=False,
        **kwargs,
    )


def make_data():
    rng = np.random.default_rng(42)
    original = rng.normal(size=(5, 4, 3)).astype(np.float32)
    original[:, 0, 0] = np.nan  # genuine missing values have no evaluation target
    X = original.copy()
    X[:, 1, 1] = np.nan  # held-out observed entries for validation
    return {"X": X, "X_ori": original}


def test_fit_samples_and_observed_values():
    torch.manual_seed(42)
    data = make_data()
    model = make_model()
    before = {k: v.clone() for k, v in model.model.state_dict().items()}
    model.fit({"X": data["X"]}, data)
    result = model.predict(data, n_sampling_times=3)
    assert result["imputation"].shape == (5, 4, 3)
    assert result["imputation_samples"].shape == (5, 3, 4, 3)
    assert np.isfinite(result["imputation_samples"]).all()
    np.testing.assert_allclose(result["imputation"], result["imputation_samples"].mean(axis=1))
    observed = ~np.isnan(data["X"])
    expected = np.broadcast_to(data["X"][:, None], result["imputation_samples"].shape)
    np.testing.assert_array_equal(
        result["imputation_samples"][np.broadcast_to(observed[:, None], expected.shape)],
        expected[np.broadcast_to(observed[:, None], expected.shape)],
    )
    assert result["imputation_samples"][:, :, 1, 1].std(axis=1).max() > 0
    assert np.isfinite(model.best_loss)
    assert any(not torch.equal(before[k], v) for k, v in model.model.state_dict().items())
    assert model.impute(data).shape == (5, 4, 3)


def test_hdf5_save_load_and_edge_masks(tmp_path):
    data = make_data()
    path = str(tmp_path / "data.h5")
    with h5py.File(path, "w") as handle:
        for k, value in data.items():
            handle[k] = value
    model = make_model(saving_path=str(tmp_path / "logs"))
    model.fit(path, path)
    assert np.isfinite(model.impute(path)).all()
    checkpoint = str(tmp_path / "model.pypots")
    model.save(checkpoint)
    restored = make_model()
    restored.load(checkpoint)
    torch.manual_seed(7)
    expected = model.predict(data, n_sampling_times=2)
    torch.manual_seed(7)
    actual = restored.predict(data, n_sampling_times=2)
    np.testing.assert_array_equal(actual["imputation_samples"], expected["imputation_samples"])
    for X in [np.zeros((1, 4, 3), dtype=np.float32), np.full((1, 4, 3), np.nan, dtype=np.float32)]:
        assert np.isfinite(restored.impute({"X": X})).all()
    assert list((tmp_path / "logs").rglob("*.pypots"))
    assert list((tmp_path / "logs").rglob("events.out.tfevents.*"))


def test_filter_is_causal_and_masks_are_informative():
    model = BackboneLIFTS(4, 3, 2, 8, 2, 16, 1, 1).eval()
    X = torch.randn(2, 4, 3)
    mask = torch.ones_like(X)
    mask[:, 0, 0] = 0
    changed = X.clone()
    changed[:, 2:] += 10
    torch.manual_seed(12)
    first = model.encoder_h(X, mask)
    torch.manual_seed(12)
    second = model.encoder_h(changed, mask)
    torch.testing.assert_close(first[:, :2], second[:, :2], rtol=0, atol=0)
    other_mask = mask.clone()
    other_mask[:, 1, 1] = 0
    torch.manual_seed(12)
    third = model.encoder_h(X, other_mask)
    assert not torch.equal(first[:, 1], third[:, 1])


@pytest.mark.parametrize(
    "kwargs", [{"d_model": 6, "n_heads": 2}, {"self_mask_rate": 0}, {"d_latent": 0}, {"n_sampling_times_train": 0}]
)
def test_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        LIFTS(n_steps=4, n_features=3, device="cpu", verbose=False, **kwargs)


def test_invalid_input_and_sampling():
    model = make_model()
    with pytest.raises(ValueError, match="shape"):
        model.predict({"X": np.zeros((1, 5, 3), dtype=np.float32)})
    for n in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="positive integer"):
            model.predict(make_data(), n_sampling_times=n)
    with pytest.raises(ValueError, match="X_ori"):
        model.fit(make_data(), {"X": make_data()["X"]})


@pytest.mark.parametrize("file_input", [False, True], ids=["dict", "hdf5"])
def test_fit_rejects_empty_X(tmp_path, monkeypatch, file_input):
    model = make_model()
    monkeypatch.setattr(model, "_train_model", lambda *args: pytest.fail("Training started with empty X"))
    X = np.empty((0, 4, 3), dtype=np.float32)
    train_set = {"X": X}
    if file_input:
        train_set = str(tmp_path / "empty.h5")
        with h5py.File(train_set, "w") as handle:
            handle["X"] = X

    with pytest.raises(ValueError, match="X must contain at least one sample"):
        model.fit(train_set)


def test_reference_checkpoint_policy_and_validation_rng_isolation():
    options = {
        "n_steps": 4,
        "n_features": 3,
        "d_latent": 2,
        "d_model": 8,
        "n_heads": 2,
        "d_ffn": 16,
        "n_layers": 1,
        "n_inner_layers": 1,
        "epochs": 8,
        "batch_size": 2,
        "patience": 1,
        "device": "cpu",
        "verbose": False,
    }
    data = make_data()
    torch.manual_seed(73)
    baseline = LIFTS(**options)
    baseline.fit({"X": data["X"]})
    torch.manual_seed(73)
    with_validation = LIFTS(**options)
    poisoned = {"X": data["X"], "X_ori": data["X_ori"] * 1000}
    with_validation.fit({"X": data["X"]}, poisoned)
    assert len(with_validation.training_history_) == 8
    eligible = [r for r in with_validation.training_history_ if r["checkpoint_eligible"]]
    assert eligible[0]["epoch"] == 3  # zero-based epoch >= 8 // 4
    assert with_validation.best_epoch == min(eligible, key=lambda r: r["joint_loss"])["epoch"]
    assert baseline.training_history_ == with_validation.training_history_
    for key, value in baseline.model.state_dict().items():
        torch.testing.assert_close(value, with_validation.model.state_dict()[key], rtol=0, atol=0)
    assert with_validation.predict(data)["imputation_samples"].shape[1] == 100
    with pytest.raises(ValueError, match="lambda_enc=0"):
        LIFTS(n_steps=4, n_features=3, lambda_enc=1, device="cpu", verbose=False)


def test_in_sample_forecasting_contract_and_target_isolation(tmp_path):
    model = make_model()
    data = make_data()
    model.fit({"X": data["X"]})
    torch.manual_seed(123)
    result = model.forecast_in_sample(data)
    assert result["forecasting_samples"].shape == (5, 100, 4, 3)
    assert result["forecasting"].shape == (5, 4, 3)
    assert np.isfinite(result["forecasting_samples"]).all()
    np.testing.assert_allclose(result["forecasting"], result["forecasting_samples"].mean(axis=1), rtol=1e-5, atol=1e-6)
    # Current/future targets cannot change one-step predictions through t=2.
    changed = data["X"].copy()
    changed[:, 2:] = 1000
    torch.manual_seed(123)
    other = model.forecast_in_sample({"X": changed})
    np.testing.assert_array_equal(result["forecasting_samples"][:, :, :3], other["forecasting_samples"][:, :, :3])
    assert not np.array_equal(result["forecasting_samples"][:, :, 3], other["forecasting_samples"][:, :, 3])
    observed = np.isfinite(data["X"])
    assert not np.array_equal(result["forecasting"][observed], data["X"][observed])
    path = str(tmp_path / "one_step.h5")
    with h5py.File(path, "w") as handle:
        handle["X"] = data["X"]
    torch.manual_seed(123)
    from_file = model.forecast_in_sample(path)
    np.testing.assert_array_equal(from_file["forecasting_samples"], result["forecasting_samples"])
    for invalid in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="positive integer"):
            model.forecast_in_sample(data, n_sampling_times=invalid)


def test_a_saved_model_is_restored_with_its_settings(tmp_path):
    model = make_model()
    model.save(str(tmp_path / "model.pypots"))
    restored = load_model(str(tmp_path / "model.pypots"), device="cpu")
    assert type(restored) is LIFTS
    assert restored._artifact_constructor["config"] == model._artifact_constructor["config"]
    weights = restored.model.state_dict()
    assert all(torch.equal(weights[key], value) for key, value in model.model.state_dict().items())


def test_complete_mask_cannot_leak_future_or_other_batch_members():
    model = BackboneLIFTS(4, 3, 2, 8, 2, 16, 1, 1).eval()
    X = torch.randn(2, 4, 3)
    complete = torch.ones_like(X)
    future_missing = complete.clone()
    future_missing[:, -1, 0] = 0
    torch.manual_seed(100)
    original = model.encoder_h(X, complete)
    torch.manual_seed(100)
    changed_future = model.encoder_h(X, future_missing)
    torch.testing.assert_close(original[:, :-1], changed_future[:, :-1], rtol=0, atol=0)
    other_member = complete.clone()
    other_member[1, 0, 0] = 0
    torch.manual_seed(100)
    changed_member = model.encoder_h(X, other_member)
    torch.testing.assert_close(original[0], changed_member[0], rtol=0, atol=0)


def test_single_latent_transition_retains_history_and_gradients():
    from pypots.nn.modules.lifts.layers import SSM_Transition_G

    transition = SSM_Transition_G(1, 8).eval()
    with torch.no_grad():
        transition.noise_fusion[-1].weight.zero_()
        transition.noise_fusion[-1].bias.zero_()
    history = torch.tensor([[[0.2], [0.8]]], requires_grad=True)
    result = transition(history, noise=torch.zeros_like(history))
    torch.testing.assert_close(result, history, rtol=0, atol=0)
    result.sum().backward()
    torch.testing.assert_close(history.grad, torch.ones_like(history), rtol=0, atol=0)


@pytest.mark.parametrize("features,latent", [(20, 20), (50, 50), (51, 50), (101, 50), (120, 60)])
def test_requested_defaults(features, latent):
    model = LIFTS(
        n_steps=4,
        n_features=features,
        d_model=8,
        n_heads=2,
        d_ffn=16,
        n_layers=1,
        n_inner_layers=1,
        device="cpu",
        verbose=False,
    )
    assert model.d_latent == latent
    assert model.batch_size == 64


@pytest.mark.parametrize(
    ("model_type", "task_options"),
    [(LIFTS, {}), (LIFTSForecaster, {"n_pred_steps": 2})],
    ids=["imputation", "forecasting"],
)
def test_data_parallel_training(monkeypatch, model_type, task_options):
    if torch.cuda.device_count() >= 2:
        device = ["cuda:0", "cuda:1"]
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        send_model = BaseModel._send_model_to_given_device

        def wrap_model(estimator):
            send_model(estimator)
            estimator.model = torch.nn.DataParallel(estimator.model)

        # Exercise the actual wrapper even on CPU-only CI runners.
        monkeypatch.setattr(BaseModel, "_send_model_to_given_device", wrap_model)

    model = model_type(
        n_steps=4,
        n_features=3,
        d_model=8,
        n_heads=2,
        d_ffn=16,
        n_layers=1,
        n_inner_layers=1,
        epochs=1,
        batch_size=3,
        device=device,
        verbose=False,
        **task_options,
    )
    assert isinstance(model.model, torch.nn.DataParallel)
    optimized = model.optimizer.torch_optimizer.param_groups[0]["params"]
    assert {id(parameter) for parameter in optimized} == {
        id(parameter) for parameter in model.model.module.backbone.parameters()
    }

    data = {"X": make_data()["X"][:4]}
    if task_options:
        data["X_pred"] = np.zeros((4, 2, 3), dtype=np.float32)
    replica_counts = []
    joint_losses = []

    def record_losses(_model, _args, output):
        counts = output["batch_size"].tolist()
        replica_counts.append(counts)
        joint_losses.append(np.average(output["loss"].detach().cpu().numpy(), weights=counts))

    with model.model.register_forward_hook(record_losses):
        model.fit(data)
    # The full batch splits unevenly across two GPUs. The tail uses one replica.
    assert replica_counts == ([[2, 1], [1]] if isinstance(device, list) else [[3], [1]])
    assert model.best_epoch == 1
    assert model.best_loss == pytest.approx(np.mean(joint_losses))
    result = model.predict({"X": data["X"]}, n_sampling_times=3)
    key = "forecasting_samples" if task_options else "imputation_samples"
    assert np.isfinite(result[key]).all()

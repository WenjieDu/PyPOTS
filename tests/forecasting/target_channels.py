"""
Test cases for forecasting fewer target channels than input channels (n_pred_features < n_features).
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
import pytest
import torch

from pypots.forecasting import FITS, MICN, TEFN, DLinear, FiLM, MixLinear, ModernTCN, SegRNN, TimeMixer, TimeMixerPP
from pypots.utils.random import set_random_seed

N_STEPS, N_FEATURES, N_PRED_STEPS, N_TARGETS = 24, 3, 6, 1
SHARED = {
    "n_steps": N_STEPS,
    "n_features": N_FEATURES,
    "n_pred_steps": N_PRED_STEPS,
    "epochs": 1,
    "batch_size": 8,
    "device": "cpu",
}
MIXER = {
    "term": "short",
    "n_layers": 1,
    "d_model": 16,
    "d_ffn": 16,
    "top_k": 2,
    "dropout": 0.0,
    "downsampling_layers": 1,
    "downsampling_window": 2,
}

# Models whose original design forecasts every input channel; targets are the first n_pred_features channels.
SELECTING = {
    "DLinear": (DLinear, {"moving_avg_window_size": 5, "individual": False, "d_model": 16}),
    "DLinear-individual": (DLinear, {"moving_avg_window_size": 5, "individual": True, "d_model": 16}),
    "SegRNN": (SegRNN, {"seg_len": 6, "d_model": 16, "dropout": 0.0}),
    "MICN": (MICN, {"n_layers": 1, "d_model": 16, "conv_kernel": [2], "dropout": 0.0}),
    "ModernTCN": (
        ModernTCN,
        {
            "patch_size": 4,
            "patch_stride": 4,
            "downsampling_ratio": 2,
            "ffn_ratio": 1,
            "num_blocks": [1],
            "large_size": [5],
            "small_size": [3],
            "dims": [16],
            "small_kernel_merged": False,
            "backbone_dropout": 0.0,
            "head_dropout": 0.0,
            "use_multi_scale": False,
        },
    ),
    "TimeMixerPP-CI": (TimeMixerPP, dict(MIXER, n_heads=2, n_kernels=2, channel_independence=True)),
    "FITS": (FITS, {"cut_freq": 6, "individual": False}),
    "FiLM": (FiLM, {"window_size": [8], "multiscale": [1, 2], "modes1": 3}),
    "TEFN": (TEFN, {"n_fod": 2}),
    "MixLinear": (MixLinear, {"period_len": 6, "lpf": 1}),
    "TimeMixer": (TimeMixer, dict(MIXER, channel_independence=False)),
    "TimeMixer-CI": (TimeMixer, dict(MIXER, channel_independence=True)),
}


def _build(model_class, params, n_pred_features):
    set_random_seed(2024)
    return model_class(**SHARED, **params, n_pred_features=n_pred_features)


@pytest.mark.parametrize("individual", [False, True])
def test_dlinear_maps_history_directly_to_a_longer_horizon(individual):
    model = DLinear(
        n_steps=6,
        n_features=3,
        n_pred_steps=8,
        n_pred_features=2,
        moving_avg_window_size=3,
        individual=individual,
        device="cpu",
    )
    for maps in (model.model.backbone.linear_seasonal, model.model.backbone.linear_trend):
        for layer in maps if individual else (maps,):
            assert layer.weight.shape == (8, 6)
            torch.testing.assert_close(layer.weight, torch.full_like(layer.weight, 1 / 6), rtol=0, atol=0)

    X = np.ones((2, 6, 3), dtype=np.float32)
    assert model.predict({"X": X})["forecasting"].shape == (2, 8, 2)


@pytest.mark.parametrize("name", sorted(SELECTING))
def test_target_channels_are_selected_without_new_parameters(name):
    model_class, params = SELECTING[name]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(16, N_STEPS, N_FEATURES)).astype("float32")

    full, subset = _build(model_class, params, N_FEATURES), _build(model_class, params, N_TARGETS)
    # Selecting targets must not change the architecture, so both share every parameter name and shape.
    assert {k: v.shape for k, v in full.model.state_dict().items()} == {
        k: v.shape for k, v in subset.model.state_dict().items()
    }
    subset.model.load_state_dict(full.model.state_dict())
    expected = full.predict({"X": X})["forecasting"][..., :N_TARGETS]
    np.testing.assert_allclose(subset.predict({"X": X})["forecasting"], expected, rtol=1e-5, atol=1e-6)

    subset.fit({"X": X, "X_pred": rng.normal(size=(16, N_PRED_STEPS, N_TARGETS)).astype("float32")})
    assert subset.predict({"X": X})["forecasting"].shape == (16, N_PRED_STEPS, N_TARGETS)


def test_timemixerpp_channel_mixing_output_keeps_time_and_channel_axes():
    model = _build(
        TimeMixerPP, dict(MIXER, n_heads=2, n_kernels=2, channel_independence=False, use_norm=False), N_FEATURES
    )
    projection = model.model.model.projection_layer
    with torch.no_grad():  # a constant per output channel must stay constant along time
        projection.weight.zero_()
        projection.bias.copy_(torch.arange(N_FEATURES, dtype=projection.bias.dtype))
    model.model.eval()
    inputs = {"X": torch.randn(2, N_STEPS, N_FEATURES), "missing_mask": torch.ones(2, N_STEPS, N_FEATURES)}
    forecast = model.model(inputs)["forecasting"].detach()
    assert torch.equal(forecast, torch.arange(N_FEATURES, dtype=forecast.dtype).expand_as(forecast))


# Whether the other input channels can change the target forecast, as each model's n_pred_features docstring states.
CHANNEL_INDEPENDENT = {
    "DLinear-individual": True,
    "TEFN": True,
    "TimeMixer-CI": True,
    "DLinear": True,
    "FITS": True,
    "FiLM": True,
    "MixLinear": True,
    "SegRNN": True,
    "MICN": False,
    "ModernTCN": False,
    "TimeMixer": False,
    "TimeMixerPP-CI": False,
}


@pytest.mark.parametrize("name", sorted(CHANNEL_INDEPENDENT))
def test_documented_channel_independence(name):
    model_class, params = SELECTING[name]
    model = _build(model_class, params, N_TARGETS)
    model.model.eval()
    generator = torch.Generator().manual_seed(0)
    X = torch.randn(4, N_STEPS, N_FEATURES, generator=generator)
    perturbed = X.clone()
    perturbed[:, :, N_TARGETS:] = torch.randn(4, N_STEPS, N_FEATURES - N_TARGETS, generator=generator)
    mask = torch.ones_like(X)
    with torch.no_grad():
        change = (
            (
                model.model({"X": X, "missing_mask": mask})["forecasting"]
                - model.model({"X": perturbed, "missing_mask": mask})["forecasting"]
            )
            .abs()
            .max()
        )
    assert (float(change) == 0.0) == CHANNEL_INDEPENDENT[name], float(change)

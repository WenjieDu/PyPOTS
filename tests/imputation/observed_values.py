"""
Test cases for keeping the observed values unchanged in the imputed data.
"""

# License: BSD-3-Clause

import pytest
import torch

from pypots.imputation import (
    FITS,
    TEFN,
    ModernTCN,
    RevIN_SCINet,
    SegRNN,
    TimeMixer,
    TimeMixerPP,
    TimesNet,
)

N_STEPS, N_FEATURES = 16, 3

MODELS = {
    "RevIN_SCINet": lambda norm: RevIN_SCINet(
        N_STEPS, N_FEATURES, n_stacks=1, n_levels=1, n_groups=1, n_decoder_layers=1, d_hidden=1
    ),
    "SegRNN": lambda norm: SegRNN(N_STEPS, N_FEATURES, seg_len=4, d_model=8, dropout=0),
    "TEFN": lambda norm: TEFN(N_STEPS, N_FEATURES, n_fod=2, apply_nonstationary_norm=norm),
    "FITS": lambda norm: FITS(N_STEPS, N_FEATURES, cut_freq=4, individual=False, apply_nonstationary_norm=norm),
    "TimesNet": lambda norm: TimesNet(
        N_STEPS, N_FEATURES, n_layers=1, top_k=1, d_model=8, d_ffn=8, n_kernels=2, apply_nonstationary_norm=norm
    ),
    "ModernTCN": lambda norm: ModernTCN(
        N_STEPS,
        N_FEATURES,
        patch_size=4,
        patch_stride=2,
        downsampling_ratio=2,
        ffn_ratio=1,
        num_blocks=[1],
        large_size=[5],
        small_size=[3],
        dims=[8],
        apply_nonstationary_norm=norm,
    ),
    "TimeMixer": lambda norm: TimeMixer(
        N_STEPS, N_FEATURES, n_layers=1, d_model=8, d_ffn=8, top_k=2, apply_nonstationary_norm=norm
    ),
    "TimeMixerPP": lambda norm: TimeMixerPP(
        N_STEPS,
        N_FEATURES,
        n_layers=1,
        d_model=8,
        d_ffn=8,
        top_k=1,
        n_heads=2,
        n_kernels=2,
        apply_nonstationary_norm=norm,
    ),
}


def make_inputs() -> dict:
    generator = torch.Generator().manual_seed(0)
    X_ori = 50 + 10 * torch.rand(4, N_STEPS, N_FEATURES, generator=generator)
    observed = (torch.rand(X_ori.shape, generator=generator) < 0.8).float()
    return {
        "X": X_ori * observed,
        "missing_mask": observed,
        "X_ori": X_ori,
        "indicating_mask": 1 - observed,
    }


@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("name", MODELS)
def test_observed_values_are_not_changed(name, norm):
    core = MODELS[name](norm).model.cpu().eval()
    inputs = make_inputs()

    with torch.no_grad():
        results = core(inputs)

    observed = inputs["missing_mask"] == 1
    torch.testing.assert_close(results["imputation"][observed], inputs["X"][observed])
    torch.testing.assert_close(results["imputation"][~observed], results["reconstruction"][~observed])


@pytest.mark.parametrize("name", ["TimesNet", "ModernTCN", "TimeMixer", "TimeMixerPP"])
def test_training_loss_uses_the_original_scale(name):
    core = MODELS[name](True).model.cpu().train()
    inputs = make_inputs()

    results = core(inputs, calc_criterion=True)

    observed = inputs["missing_mask"]
    error = torch.abs(results["reconstruction"] - inputs["X"]) * observed
    torch.testing.assert_close(results["loss"], error.sum() / observed.sum())

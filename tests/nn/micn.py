"""Check the MICN modules against the design of the paper and the official code."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
import pytest
import torch

from pypots.imputation import MICN
from pypots.nn.modules.micn import BackboneMICN, MultiScaleDecomposition


@pytest.mark.parametrize("n_steps,kernels", [(120, [12, 16]), (97, [5, 16]), (50, [7, 9]), (4, [1, 2])])
def test_isometric_convolution_keeps_the_downsampled_length(n_steps, kernels):
    backbone = BackboneMICN(n_steps, n_pred_features=3, n_layers=1, d_model=8, conv_kernel=kernels)
    layer = backbone.conv_trans.mic[0]
    for conv, isometric in zip(layer.conv, layer.isometric_conv):
        downsampled = conv(torch.zeros(1, 8, n_steps)).shape[-1]
        assert isometric.kernel_size == (downsampled,)
    assert backbone(torch.randn(2, n_steps, 8)).shape == (2, n_steps, 3)


def test_decomposition_averages_the_scales_without_learned_weights():
    decomposition = MultiScaleDecomposition([3, 5])
    assert not list(decomposition.parameters())
    x = torch.randn(2, 12, 3)
    seasonal, trend = decomposition(x)
    torch.testing.assert_close(seasonal + trend, x)
    # step 6 is far from both ends, so no padding takes part
    torch.testing.assert_close(trend[:, 6], (x[:, 5:8].mean(1) + x[:, 4:9].mean(1)) / 2)


def test_feed_forward_network_is_not_linear():
    layer = BackboneMICN(24, 1, 1, 8, [2, 4]).conv_trans.mic[0].eval()
    x = torch.randn(4, 8)
    middle = layer.fnn(x) + layer.fnn(-x) - 2 * layer.fnn(torch.zeros_like(x))
    assert middle.abs().max() > 1e-4


def test_imputer_takes_the_paper_kernels_for_one_feature():
    data = {"X": np.random.default_rng(0).normal(size=(4, 48, 1)).astype("float32")}
    data["X"][:, 3] = np.nan
    model = MICN(48, 1, n_layers=1, d_model=8, conv_kernel=[12, 16], epochs=1, device="cpu", verbose=False)
    model.fit(data)
    assert np.isfinite(model.predict(data)["imputation"]).all()

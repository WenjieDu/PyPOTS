"""TimeMixer++ recursively convolves the preceding scale (Eq. 1)."""

# License: BSD-3-Clause

import pytest
import torch
from torch import nn

from pypots.anomaly_detection import TimeMixerPP as Detector
from pypots.forecasting import TimeMixerPP as Forecaster
from pypots.imputation import TimeMixerPP as Imputer


@pytest.mark.parametrize(
    "model,extra",
    [
        (Imputer, {}),
        (Detector, {"anomaly_rate": 0.1}),
        (Forecaster, {"n_pred_steps": 4, "n_pred_features": 2, "term": "long"}),
    ],
)
@pytest.mark.parametrize("independent", [True, False])
def test_recursive_strided_convolution(model, extra, independent):
    backbone = model(
        n_steps=15,
        n_features=2,
        n_layers=1,
        d_model=4,
        d_ffn=4,
        top_k=1,
        n_heads=1,
        n_kernels=1,
        downsampling_layers=2,
        channel_mixing=False,
        channel_independence=independent,
        device="cpu",
        verbose=False,
        **extra,
    ).model.model
    conv = backbone.down_pool
    assert isinstance(conv, nn.Conv1d) and conv.stride == (2,)
    with torch.no_grad():
        nn.init.dirac_(conv.weight)
        conv.weight.mul_(2)
    x = torch.arange(60.0).reshape(2, 15, 2)
    marks = x[:, :, :1]
    scales, times = backbone._BackboneTimeMixerPP__multi_scale_process_inputs(x, marks)
    torch.testing.assert_close(scales[1], 2 * x[:, :14:2])
    torch.testing.assert_close(scales[2], 4 * x[:, :12:4])
    torch.testing.assert_close(times[2], marks[:, :12:4])
    scales[2].sum().backward()
    assert conv.weight.grad.abs().sum() > 0

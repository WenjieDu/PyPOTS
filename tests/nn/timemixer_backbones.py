"""Regression tests for TimeMixer and TimeMixer++ backbones with use_norm (issues #968 and #969)."""

# License: BSD-3-Clause

import pytest
import torch

from pypots.nn.modules.timemixer import BackboneTimeMixer
from pypots.nn.modules.timemixer.layers import DFT_series_decomp
from pypots.nn.modules.timemixerpp import BackboneTimeMixerPP


@pytest.mark.parametrize("use_x_mark", [False, True])
def test_timemixer_backbone_forecast_and_anomaly_detection_with_use_norm(use_x_mark):
    backbone = BackboneTimeMixer(
        task_name="long_term_forecast",
        n_steps=8,
        n_features=3,
        n_pred_steps=4,
        n_pred_features=3,
        n_layers=1,
        d_model=8,
        d_ffn=16,
        dropout=0.0,
        top_k=2,
        channel_independence=True,
        decomp_method="moving_avg",
        moving_avg=3,
        downsampling_layers=1,
        downsampling_window=2,
        downsampling_method="avg",
        use_future_temporal_feature=False,
        use_norm=True,
        embed="timeF",
        freq="h",
    )
    x = 10.0 + torch.randn(2, 8, 3)
    x_mark = torch.zeros(2, 8, 4) if use_x_mark else None
    out = backbone.forecast(x, x_mark)
    assert out.shape == (2, 4, 3)
    assert torch.isfinite(out).all()

    anomaly_backbone = BackboneTimeMixer(
        task_name="anomaly_detection",
        n_steps=8,
        n_features=3,
        n_pred_steps=8,
        n_pred_features=3,
        n_layers=1,
        d_model=8,
        d_ffn=16,
        dropout=0.0,
        top_k=2,
        channel_independence=True,
        decomp_method="moving_avg",
        moving_avg=3,
        downsampling_layers=1,
        downsampling_window=2,
        downsampling_method="avg",
        use_future_temporal_feature=False,
        use_norm=True,
        embed="timeF",
        freq="h",
    )
    anomaly_calls = []
    orig_forward = anomaly_backbone.normalize_layers[0].forward

    def spy_forward(*args, **kwargs):
        anomaly_calls.append(kwargs.get("mode"))
        return orig_forward(*args, **kwargs)

    anomaly_backbone.normalize_layers[0].forward = spy_forward
    dec_out = anomaly_backbone.anomaly_detection(x)
    assert dec_out.shape == (2, 8, 3)
    assert torch.isfinite(dec_out).all()
    assert anomaly_calls == ["norm", "denorm"]


@pytest.mark.parametrize("use_x_mark", [False, True])
def test_timemixerpp_backbone_forecast_and_anomaly_detection_with_use_norm(use_x_mark):
    backbone = BackboneTimeMixerPP(
        task_name="long_term_forecast",
        n_steps=8,
        n_features=3,
        n_pred_steps=4,
        n_pred_features=3,
        n_layers=1,
        d_model=8,
        d_ffn=16,
        n_heads=2,
        dropout=0.0,
        top_k=2,
        n_kernels=2,
        channel_mixing=False,
        channel_independence=True,
        downsampling_layers=1,
        downsampling_window=2,
        downsampling_method="avg",
        use_future_temporal_feature=False,
        use_norm=True,
        embed="timeF",
        freq="h",
    )
    x = 10.0 + torch.randn(2, 8, 3)
    x_mark = torch.zeros(2, 8, 4) if use_x_mark else None
    out = backbone.forecast(x, x_mark)
    assert out.shape == (2, 4, 3)
    assert torch.isfinite(out).all()

    anomaly_backbone = BackboneTimeMixerPP(
        task_name="anomaly_detection",
        n_steps=8,
        n_features=3,
        n_pred_steps=8,
        n_pred_features=3,
        n_layers=1,
        d_model=8,
        d_ffn=16,
        n_heads=2,
        dropout=0.0,
        top_k=2,
        n_kernels=2,
        channel_mixing=False,
        channel_independence=True,
        downsampling_layers=1,
        downsampling_window=2,
        downsampling_method="avg",
        use_future_temporal_feature=False,
        use_norm=True,
        embed="timeF",
        freq="h",
    )
    anomaly_calls = []
    orig_forward = anomaly_backbone.revin_layers[0].forward

    def spy_forward(*args, **kwargs):
        anomaly_calls.append(kwargs.get("mode"))
        return orig_forward(*args, **kwargs)

    anomaly_backbone.c_out = 3
    anomaly_backbone.revin_layers[0].forward = spy_forward
    dec_out = anomaly_backbone.anomaly_detection(x)
    assert dec_out.shape == (2, 8, 3)
    assert torch.isfinite(dec_out).all()
    assert anomaly_calls == ["norm", "denorm"]


@pytest.mark.parametrize("steps", [8, 9])
def test_dft_keeps_dominant_temporal_frequency_per_sample_and_channel(steps):
    from pypots.nn.modules.timemixer.layers import DFT_series_decomp

    phase = torch.arange(steps, dtype=torch.float64)[None, :, None] * (2 * torch.pi / steps)
    amplitudes = torch.tensor([[[1, 20]], [[30, 2]]])
    dominant = amplitudes * (phase * torch.tensor([1, 2])).cos()
    residual = 50 + 0.5 * amplitudes * (3 * phase).sin()
    season, trend = DFT_series_decomp(top_k=1)(dominant + residual)
    torch.testing.assert_close(season, dominant)
    torch.testing.assert_close(trend, residual)


@pytest.mark.parametrize("n_steps", [1, 2, 5, 12])
@pytest.mark.parametrize("n_channels", [1, 7, 32])
def test_dft_decomposition_with_few_steps_or_channels(n_steps, n_channels):
    x = torch.randn(3, n_steps, n_channels, dtype=torch.float64)
    season, trend = DFT_series_decomp(top_k=5)(x)
    assert season.shape == trend.shape == x.shape
    torch.testing.assert_close(season + trend, x)
    torch.testing.assert_close(season.mean(dim=1), torch.zeros(3, n_channels, dtype=torch.float64))


@pytest.mark.parametrize("d_model", [4, 32])
@pytest.mark.parametrize("task_name", ["long_term_forecast", "imputation", "anomaly_detection"])
def test_timemixer_with_dft_decomposition_does_not_mix_samples(task_name, d_model):
    n_steps, n_features = 12, 3
    n_pred_steps = 4 if task_name == "long_term_forecast" else n_steps
    torch.manual_seed(0)
    backbone = BackboneTimeMixer(
        task_name=task_name,
        n_steps=n_steps,
        n_features=n_features,
        n_pred_steps=n_pred_steps,
        n_pred_features=n_features,
        n_layers=2,
        d_model=d_model,
        d_ffn=16,
        dropout=0.0,
        top_k=5,
        channel_independence=True,
        decomp_method="dft_decomp",
        moving_avg=3,
        downsampling_layers=1,
        downsampling_window=2,
        downsampling_method="avg",
        use_future_temporal_feature=False,
        use_norm=True,
        embed="fixed",
        freq="h",
    ).eval()
    x = torch.randn(4, n_steps, n_features)

    def run(samples):
        if task_name == "long_term_forecast":
            return backbone.forecast(samples, None)
        if task_name == "imputation":
            return backbone.imputation(samples, None)
        return backbone.anomaly_detection(samples)

    with torch.no_grad():
        together = run(x)
        alone = torch.cat([run(sample.unsqueeze(0)) for sample in x])
    assert together.shape == (4, n_pred_steps, n_features)
    torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)

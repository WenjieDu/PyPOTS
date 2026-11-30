"""Exercise the channel-wise embedding and the switched models' output paths."""

# License: BSD-3-Clause

import pytest
import torch

from pypots.cli.utils import get_model_class
from pypots.nn.modules.saits import ChannelwiseSaitsEmbedding


@pytest.mark.parametrize("individual", [False, True])
def test_embedding(individual):
    X = torch.tensor([[[3.0, 0.0, 1.0], [0.0, 7.0, -2.0]]])
    mask = torch.tensor([[[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]])
    embedding = ChannelwiseSaitsEmbedding(n_features=3, individual=individual)
    assert sum(p.numel() for p in embedding.parameters()) == (9 if individual else 3)
    result = embedding(X, mask)
    assert result.shape == X.shape
    torch.testing.assert_close(result, X, rtol=0, atol=0)

    # Use different affine maps to exercise individual parameters and a nonzero mask weight.
    with torch.no_grad():
        if individual:
            embedding.weight.copy_(torch.tensor([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]))
            embedding.bias.copy_(torch.tensor([1.0, 2.0, 3.0]))
            expected = torch.tensor([[[10.0, 2.0, 16.0], [4.0, 35.0, -2.0]]])
        else:
            embedding.embedding_layer.weight.copy_(torch.tensor([[2.0, 3.0]]))
            embedding.embedding_layer.bias.fill_(1.0)
            expected = torch.tensor([[[10.0, 1.0, 6.0], [4.0, 18.0, 0.0]]])
    torch.testing.assert_close(embedding(X, mask), expected)
    changed = X.clone()
    changed[0, 0, 0] += 2
    remasked = mask.clone()
    remasked[0, 1, 0] = 0
    for result in (embedding(changed, mask), embedding(X, remasked)):
        torch.testing.assert_close(result[..., 1:], expected[..., 1:], rtol=0, atol=0)
        assert not torch.equal(result[..., 0], expected[..., 0])


def _mixes(layer):
    return pytest.mark.xfail(reason=f"{layer} mixes channels", raises=AssertionError, strict=True)


@pytest.mark.parametrize(
    "task,name,params",
    [
        ("forecasting", "FITS", {"individual": False}),
        ("forecasting", "FITS", {"individual": True}),
        pytest.param("imputation", "FITS", {"individual": False}, marks=_mixes("FITS output_projection")),
        pytest.param("imputation", "FITS", {"individual": True}, marks=_mixes("FITS output_projection")),
        *[(task, "SegRNN", {}) for task in ("forecasting", "imputation", "anomaly_detection")],
        *[
            pytest.param(
                task,
                "DLinear",
                {"individual": individual},
                marks=[] if individual else [_mixes("DLinear linear_seasonal_output and linear_trend_output")],
            )
            for task in ("forecasting", "imputation", "anomaly_detection")
            for individual in (False, True)
        ],
        ("forecasting", "MixLinear", {}),
        *[
            pytest.param(task, "FiLM", {}, marks=_mixes("FiLM output_projection"))
            for task in ("forecasting", "imputation", "anomaly_detection")
        ],
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
@pytest.mark.parametrize("change", ["value", "mask"])
def test_model_channel_isolation(task, name, params, change):
    model_params = {
        "FITS": {"cut_freq": 6},
        "SegRNN": {"seg_len": 6, "d_model": 16, "dropout": 0.0},
        "DLinear": {"moving_avg_window_size": 5},
        "MixLinear": {"period_len": 6, "lpf": 1},
        "FiLM": {"window_size": [8], "multiscale": [1, 2], "modes1": 3},
    }
    torch.manual_seed(2024)
    forecast = task == "forecasting"
    task_params = {
        "forecasting": {"n_pred_steps": 6, "n_pred_features": 3},
        "imputation": {},
        "anomaly_detection": {"anomaly_rate": 0.1},
    }
    model = get_model_class(task, name)(
        n_steps=24, n_features=3, device="cpu", **task_params[task], **model_params[name], **params
    ).model.eval()
    with torch.no_grad():
        for embedding in model.modules():
            if isinstance(embedding, ChannelwiseSaitsEmbedding):
                weight = embedding.weight if embedding.individual else embedding.embedding_layer.weight
                weight[:, 1].fill_(0.75)

    X = torch.randn(2, 24, 3)
    X[:, 8:14, 0] = 0
    mask = torch.ones_like(X)
    perturbed, remasked = X.clone(), mask.clone()
    if change == "value":
        perturbed[:, :, 0] += 0.75
    else:
        remasked[:, 8:14, 0] = 0

    key = "forecasting" if forecast else "reconstruction"
    with torch.inference_mode():
        before = model({"X": X, "missing_mask": mask})[key]
        after = model({"X": perturbed, "missing_mask": remasked})[key]
    torch.testing.assert_close(before[..., 1:], after[..., 1:])
    assert not torch.allclose(before[..., 0], after[..., 0])

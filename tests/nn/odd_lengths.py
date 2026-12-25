"""Check that windows of odd and very short lengths survive the way through the frequency domain."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import pytest
import torch

from pypots.imputation import SAITS, Autoformer, ETSformer, Informer, TimeMixerPP, TimesNet, TSLANet
from pypots.nn.modules.autoformer.layers import AutoCorrelation
from pypots.nn.modules.fits import BackboneFITS
from pypots.nn.modules.koopa.layers import FourierFilter
from pypots.nn.modules.timellm.backbone import BackboneTimeLLM


@pytest.mark.parametrize("length", [4, 5])
def test_timellm_lags(length):
    model = BackboneTimeLLM.__new__(BackboneTimeLLM)
    model.top_k = 5
    lags = model.calc_lags(torch.ones(1, length, 1))
    assert sorted(lags[0].tolist()) == list(range(length))


def test_fits_returns_the_window_and_the_horizon():
    assert BackboneFITS(24, 3, 7, cut_freq=4, individual=False)(torch.randn(2, 24, 3)).shape == (2, 31, 3)


def test_koopa_splits_an_odd_window():
    x = torch.randn(2, 25, 3)
    variant, invariant = FourierFilter([1])(x)
    torch.testing.assert_close(variant + invariant, x)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("length", [2, 3, 4, 5])
def test_autocorrelation_finds_every_delay(length, training):
    operator = AutoCorrelation(attention_dropout=0).train(training)
    for delay in range(length):
        k = torch.eye(length)[0].view(1, length, 1, 1)
        q, v = k.roll(-delay, 1), torch.arange(float(length)).view(1, length, 1, 1)
        output, correlation = operator(q, k, v)
        found = (length - delay) % length
        assert correlation.shape[1] == length and correlation.argmax(1).item() == found
        torch.testing.assert_close(output, v.roll(-found, 1))  # so short a window aggregates one delay


SHORT = {"n_features": 1, "d_model": 8, "epochs": 1, "device": "cpu"}


@pytest.mark.parametrize(
    "model",
    [
        lambda: Autoformer(n_steps=1, n_layers=1, n_heads=1, d_ffn=8, moving_avg_window_size=1, factor=1, **SHORT),
        lambda: Informer(n_steps=1, n_layers=1, n_heads=1, d_ffn=8, factor=1, **SHORT),
    ],
)
def test_a_window_of_one_step_is_imputed(model):
    X = torch.tensor([[[2.0]], [[float("nan")]]])
    imputation = model().predict({"X": X})["imputation"]
    assert imputation[0, 0, 0] == 2 and torch.isfinite(torch.as_tensor(imputation)).all()


@pytest.mark.parametrize(
    "model,message",
    [
        (lambda: SAITS(1, 1, 1, 8, 1, 8, 8, 8, device="cpu"), "n_steps must be at least 2"),
        (lambda: TimesNet(1, 1, 1, 1, 8, 8, 1, device="cpu"), "at least 2"),
        (lambda: ETSformer(1, 1, 1, 1, 8, 1, 8, 1, device="cpu"), "at least 3"),
        (lambda: TimesNet(n_steps=4, n_layers=1, top_k=3, d_ffn=8, n_kernels=1, **SHORT), "between 1 and 2"),
        (lambda: ETSformer(4, 1, 1, 1, 8, 1, 8, 2, device="cpu"), "must be at most 1"),
        (lambda: TimeMixerPP(8, 1, 1, 8, 8, 1, 1, 1, device="cpu"), "Use fewer downsampling_layers"),
        (lambda: TSLANet(8, 1, 1, 2, 8, mask_ratio=0, device="cpu"), "needs a mask_ratio above 0"),
    ],
)
def test_a_window_that_is_too_short_is_refused_in_words(model, message):
    with pytest.raises(ValueError, match=message):
        instance = model()
        instance.predict({"X": torch.randn(2, instance.n_steps, 1)})

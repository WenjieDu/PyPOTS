"""Regression test for FEDformerDecoder.forward wiring (issue #970)."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import pytest
import torch

from pypots.nn.modules.fedformer import FEDformerDecoder, FEDformerEncoder
from pypots.nn.modules.fedformer.layers import SeriesDecompositionMultiBlock


def test_decoder_reads_memory_and_trend():
    torch.manual_seed(0)
    kwargs = {"n_heads": 8, "d_model": 16, "d_ffn": 16, "moving_avg_window_size": 3, "dropout": 0.0, "modes": 4}
    encoder = FEDformerEncoder(n_steps=16, n_layers=1, **kwargs).eval()
    decoder = FEDformerDecoder(n_steps=16, n_pred_steps=4, n_layers=1, d_output=3, **kwargs).eval()
    memory, _ = encoder(torch.randn(2, 16, 16))
    x = torch.randn(2, 12, 16)
    with torch.no_grad():
        seasonal, trend = decoder(x, memory)
        assert seasonal.shape == trend.shape == (2, 12, 3)
        # the memory now reaches cross-attention, and an initial trend is carried through
        assert not torch.allclose(decoder(x, memory + torch.randn_like(memory))[0], seasonal)
        shifted_trend = decoder(x, memory, trend=torch.ones(2, 12, 3))[1]
        torch.testing.assert_close(shifted_trend, trend + 1.0)


def test_moe_decomposition_at_each_encoder_and_decoder_stage():
    kwargs = {
        "n_steps": 16,
        "n_layers": 1,
        "d_model": 8,
        "n_heads": 2,
        "d_ffn": 16,
        "moving_avg_window_size": [2, 3],
        "dropout": 0.0,
    }
    encoder = FEDformerEncoder(**kwargs)
    decoder = FEDformerDecoder(n_pred_steps=4, d_output=3, **kwargs)
    blocks = [
        m for model in (encoder, decoder) for m in model.modules() if isinstance(m, SeriesDecompositionMultiBlock)
    ]
    assert len(blocks) == 5
    assert len({id(m.layer.weight) for m in blocks}) == 5

    # Equation 8 with logits [x, 0] and replicated endpoints.
    block = blocks[0]
    with torch.no_grad():
        block.layer.weight.copy_(torch.tensor([[1.0], [0.0]]))
        block.layer.bias.zero_()
    x = torch.tensor([[[-2.0], [1.0], [4.0]]])
    seasonal, trend = block(x)
    short = torch.tensor([[[-0.5], [2.5], [4.0]]])
    long = torch.tensor([[[-1.0], [1.0], [3.0]]])
    torch.testing.assert_close(trend, x.sigmoid() * short + (1 - x.sigmoid()) * long)
    torch.testing.assert_close(seasonal, x - trend)

    memory, _ = encoder(torch.randn(2, 16, 8))
    seasonal, trend = decoder(torch.randn(2, 12, 8), memory)
    (seasonal + trend).square().mean().backward()
    assert all(m.layer.weight.grad is not None for m in blocks)


@pytest.mark.parametrize("windows", [[], [3, 0], [2.5, 3]])
def test_mixture_requires_positive_integer_windows(windows):
    with pytest.raises(ValueError, match="positive integers"):
        SeriesDecompositionMultiBlock(windows)

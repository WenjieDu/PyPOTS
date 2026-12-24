"""The forecast of TimeMixer++ comes from its finest scale."""

import torch

from pypots.forecasting import TimeMixerPP
from pypots.nn.modules.timemixerpp import BackboneTimeMixerPP


def test_forecast_uses_the_finest_scale():
    torch.manual_seed(0)
    model = TimeMixerPP(
        16,
        2,
        4,
        2,
        term="long",
        n_layers=1,
        d_model=4,
        d_ffn=4,
        top_k=1,
        n_heads=2,
        n_kernels=1,
        downsampling_layers=1,
        device="cpu",
        verbose=False,
    ).model.eval()
    backbone = next(module for module in model.modules() if isinstance(module, BackboneTimeMixerPP))
    inputs = {"X": torch.randn(2, 16, 2), "missing_mask": torch.ones(2, 16, 2)}
    before = model(inputs)["forecasting"]
    torch.nn.init.zeros_(backbone.predict_layers[1].weight)
    assert torch.equal(model(inputs)["forecasting"], before)
    torch.nn.init.zeros_(backbone.predict_layers[0].weight)
    assert not torch.equal(model(inputs)["forecasting"], before)

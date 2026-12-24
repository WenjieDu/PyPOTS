"""Check that imputers return the observed values as they were given."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import pytest
import torch

from pypots.cli.workflows.model_registry import get_model_class
from pypots.imputation.backtest.candidates import build_model, candidate_config

# these models normalize or embed the input before the network
MODELS = ["FITS", "ModernTCN", "RevIN_SCINet", "SegRNN", "TEFN", "TimeMixer", "TimeMixerPP", "TimesNet"]


@pytest.mark.parametrize("name", MODELS)
def test_observed_values_and_their_loss_stay_on_the_scale_of_the_input(name):
    torch.manual_seed(0)
    x = 5 + 3 * torch.randn(4, 24, 3)
    mask = (torch.rand_like(x) > 0.2).float()
    cls = get_model_class("imputation", name)
    config = candidate_config(name, cls, x.masked_fill(mask == 0, torch.nan).numpy(), {}, 1)
    if "apply_nonstationary_norm" in config:
        config["apply_nonstationary_norm"] = True
    core = build_model(cls, config, "cpu", 1).model
    with torch.no_grad():
        for parameter in core.parameters():  # an embedding may start as the identity
            parameter.add_(0.1 * torch.randn_like(parameter))
    inputs = {"X": x * mask, "missing_mask": mask, "X_ori": x, "indicating_mask": 1 - mask}
    result = core.eval()(inputs)
    torch.testing.assert_close(result["imputation"] * mask, x * mask, rtol=0, atol=0)

    seen = []
    core.training_loss.register_forward_pre_hook(lambda _, args: seen.append(args[1]))
    core.train()(inputs, calc_criterion=True)
    torch.testing.assert_close(seen[0] * mask, x * mask, rtol=0, atol=0)

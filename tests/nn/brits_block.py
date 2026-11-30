"""Tests for the BRITS wrapper block."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
import torch

from pypots.compose import ComposedImputer, derive_profile
from pypots.data.utils import _parse_delta_torch
from pypots.nn.blocks import build_block


def test_batched_deltas_match_the_brits_dataset():
    torch.manual_seed(0)
    mask = (torch.rand(4, 9, 3) > 0.4).float()
    block = build_block("brits_backbone", {"B": 4, "L": 9, "C": 3}, rnn_hidden_size=8)
    torch.testing.assert_close(block.module.deltas(mask), _parse_delta_torch(mask), rtol=0, atol=0)


def test_block_matches_the_backbone_fed_like_pypots_brits():
    torch.manual_seed(0)
    X, mask = torch.randn(4, 9, 3), (torch.rand(4, 9, 3) > 0.4).float()
    X = X * mask
    block = build_block("brits_backbone", {"B": 4, "L": 9, "C": 3}, rnn_hidden_size=8).eval()
    backward_X, backward_mask = torch.flip(X, dims=[1]), torch.flip(mask, dims=[1])
    inputs = {
        "forward": {"X": X, "missing_mask": mask, "deltas": _parse_delta_torch(mask)},
        "backward": {"X": backward_X, "missing_mask": backward_mask, "deltas": _parse_delta_torch(backward_mask)},
    }
    with torch.no_grad():
        _, forward_reconstruction, backward_reconstruction, *_ = block.module.backbone(inputs)
        expected = (forward_reconstruction + backward_reconstruction) / 2
        torch.testing.assert_close(block(X, mask), expected, rtol=0, atol=0)


def test_composed_brits_imputer_trains():
    spec = {"spec_version": 1, "task": "imputation", "dims": {"T": 10, "F": 3}, "stages": [{"block": "brits_backbone"}]}
    rng = np.random.default_rng(0)
    X_ori = rng.normal(size=(12, 10, 3))
    X = X_ori.copy()
    X[rng.random(X.shape) < 0.2] = np.nan
    model = ComposedImputer(spec, epochs=1, device="cpu", verbose=False)
    model.fit({"X": X}, {"X": X, "X_ori": X_ori})
    imputed = model.predict({"X": X})["imputation"]
    observed = ~np.isnan(X)
    assert np.isfinite(imputed).all()
    np.testing.assert_allclose(imputed[observed], X[observed], rtol=0, atol=1e-6)
    claims = derive_profile(spec)["capabilities"]
    assert "read the mask" in claims["nan_input"]["note"]
    assert "Other features can affect imputation" in claims["nan_input"]["note"]

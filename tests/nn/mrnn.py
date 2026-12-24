"""M-RNN must estimate a value without seeing it, and from everything else that its paper lets it see."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import pytest
import torch

from pypots.data.utils import _parse_delta_torch
from pypots.nn.modules.mrnn import BackboneMRNN


def _inputs(X, mask):
    sides = {}
    for side, x, m in (("forward", X, mask), ("backward", X.flip(1), mask.flip(1))):
        sides[side] = {"X": x, "missing_mask": m, "deltas": _parse_delta_torch(m)}
    return sides


@pytest.mark.parametrize("n_features", [1, 3])
def test_an_estimate_depends_on_the_other_values_only(n_features):
    torch.manual_seed(0)
    model = BackboneMRNN(6, n_features, 8).eval()
    X, step, feature = torch.randn(1, 6, n_features), 2, 0
    changed = X.clone()
    changed[0, step, feature] += 5
    mask = torch.ones_like(X)
    for before, after in zip(model(_inputs(X, mask))[::2], model(_inputs(changed, mask))[::2], strict=True):
        moved = (before != after)[0]
        assert not moved[step, feature]
        assert moved[[0, 1, 3, 4, 5], feature].all()  # the same feature, earlier and later
    if n_features > 1:
        assert moved[step, 1:].all()  # the other features at the same step, in the imputation block

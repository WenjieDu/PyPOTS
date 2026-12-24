"""Check that an odd number of steps survives the way through the frequency domain."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from pypots.nn.modules.fits import BackboneFITS
from pypots.nn.modules.koopa.layers import FourierFilter


def test_fits_returns_the_window_and_the_horizon():
    assert BackboneFITS(24, 3, 7, cut_freq=4, individual=False)(torch.randn(2, 24, 3)).shape == (2, 31, 3)


def test_koopa_splits_an_odd_window():
    x = torch.randn(2, 25, 3)
    variant, invariant = FourierFilter([1])(x)
    torch.testing.assert_close(variant + invariant, x)

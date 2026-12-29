"""Implementation of tests.data.utils."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import unittest

import numpy as np
import pytest
import torch

from pypots.data import (
    inverse_sliding_window,
    parse_delta,
    sliding_window,
)
from pypots.utils.logging import logger


class TestDataSavingAndLoading(unittest.TestCase):
    logger.info("Running tests for data utils...")

    @pytest.mark.xdist_group(name="data-utils")
    def test_0_sliding_window(self):
        data = np.random.randn(102, 5)
        window_size = 10
        stride = 10
        samples = sliding_window(data, window_size, stride)
        assert len(samples) == 10
        restored_data = inverse_sliding_window(samples, stride)
        assert len(restored_data) == 100


@pytest.mark.parametrize("batched", [False, True])
def test_parse_delta_boolean_tensor(batched):
    mask = torch.tensor([[True, False], [False, True], [False, True], [True, False]])
    if batched:
        mask = torch.stack([mask, torch.zeros_like(mask)])

    delta = parse_delta(mask)
    torch.testing.assert_close(delta, parse_delta(mask.float()))
    np.testing.assert_array_equal(delta.numpy(), parse_delta(mask.numpy()))

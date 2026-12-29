"""
Test cases for metric functions
"""

# Created by Wenjie Du <wdu@time-series.ai>
# License: BSD-3-Clause

import unittest

import numpy as np
import pytest
import torch

from pypots.nn.functional import calc_quantile_crps, calc_quantile_crps_sum


class TestMetrics(unittest.TestCase):
    @pytest.mark.xdist_group(name="metric-quantile-crps")
    def test_quantile_crps(self):
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.mps, "is_available") and torch.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        P = torch.randn(2, 6, 3, 5, device=device)
        T = torch.randn(2, 3, 5, device=device)
        M = torch.ones(2, 3, 5, device=device)
        calc_quantile_crps(P, T, M)


@pytest.mark.parametrize("array", [np.asarray, torch.as_tensor])
@pytest.mark.parametrize("mask_dtype", [bool, int, float])
def test_quantile_crps_sum_mask_dtypes(array, mask_dtype):
    predictions = array([[[[1.0, 1.0], [3.0, 0.0]]] * 2])
    targets = array([[[1.0, 1.0], [1.0, 0.0]]])
    masks = array(np.array([[[1, 1], [1, 0]]], dtype=mask_dtype))

    # Only the second step has an error. Its weight is 1/2, giving (2 * 0.5) / (2 + 0.5).
    assert calc_quantile_crps_sum(predictions, targets, masks) == pytest.approx(0.4)


if __name__ == "__main__":
    unittest.main()

"""
Test cases for Mean imputation method.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import unittest

import numpy as np
import pytest
import torch

from pypots.imputation import Mean
from pypots.nn.functional import calc_mse
from pypots.utils.logging import logger
from tests.global_test_config import (
    DATA,
    GENERAL_H5_TEST_SET_PATH,
    GENERAL_H5_TRAIN_SET_PATH,
    GENERAL_H5_VAL_SET_PATH,
    TEST_SET,
)


class TestMean(unittest.TestCase):
    logger.info("Running tests for an imputation model Mean...")
    mean = Mean()

    @pytest.mark.xdist_group(name="imputation-mean")
    def test_0_impute(self):
        # if input data is numpy ndarray
        test_X_imputed = self.mean.predict(TEST_SET)["imputation"]
        assert not np.isnan(test_X_imputed).any(), "Output still has missing values after running impute()."
        test_MSE = calc_mse(test_X_imputed, DATA["test_X_ori"], DATA["test_X_indicating_mask"])
        logger.info(f"Mean test_MSE: {test_MSE}")

        # if input data is torch tensor
        X = torch.from_numpy(np.copy(TEST_SET["X"]))
        test_X_ori = torch.from_numpy(np.copy(DATA["test_X_ori"]))
        test_X_indicating_mask = torch.from_numpy(np.copy(DATA["test_X_indicating_mask"]))

        test_X_imputed = self.mean.predict({"X": X})["imputation"]
        assert not torch.isnan(test_X_imputed).any(), "Output still has missing values after running impute()."
        test_MSE = calc_mse(test_X_imputed, test_X_ori, test_X_indicating_mask)
        logger.info(f"Mean test_MSE: {test_MSE}")

    @pytest.mark.xdist_group(name="imputation-mean")
    def test_1_all_nan_feature(self):
        """Test that a feature with all NaN values is filled with 0.0 instead of propagating NaN."""
        X = np.random.randn(5, 10, 3)
        X[:, :, 1] = np.nan  # feature 1 is entirely NaN
        result = self.mean.predict({"X": X})["imputation"]
        assert not np.isnan(result).any(), "All-NaN feature should be filled with 0.0, not propagate NaN."

        # Same test with torch tensor
        X_t = torch.randn(5, 10, 3)
        X_t[:, :, 1] = float("nan")
        result_t = self.mean.predict({"X": X_t})["imputation"]
        assert not torch.isnan(result_t).any(), "All-NaN feature should be filled with 0.0 for torch input."

    @pytest.mark.xdist_group(name="imputation-mean")
    def test_2_list_input(self):
        """Test that list input with missing values is converted and imputed correctly."""
        X = np.random.randn(5, 10, 3)
        X[0, 0, 0] = np.nan
        X[2, 5, 1] = np.nan
        X_list = X.tolist()
        result = self.mean.predict({"X": X_list})["imputation"]
        assert not np.isnan(result).any(), "List input with NaN should be converted and imputed."

    @pytest.mark.xdist_group(name="imputation-mean")
    def test_4_lazy_loading(self):
        self.mean.fit(GENERAL_H5_TRAIN_SET_PATH, GENERAL_H5_VAL_SET_PATH)
        imputation_results = self.mean.predict(GENERAL_H5_TEST_SET_PATH)
        assert not np.isnan(imputation_results["imputation"]).any(), (
            "Output still has missing values after running impute()."
        )

        test_MSE = calc_mse(
            imputation_results["imputation"],
            DATA["test_X_ori"],
            DATA["test_X_indicating_mask"],
        )
        logger.info(f"Lazy-loading Mean test_MSE: {test_MSE}")


@pytest.mark.parametrize("array", [np.asarray, torch.as_tensor])
def test_half_precision_mean(array):
    # The sum of the observed values exceeds the float16 range, but their mean fits.
    expected = np.full((1, 1024, 1), 100, dtype=np.float16)
    X = array(expected.copy())
    X[0, 777, 0] = float("nan")
    actual = Mean().predict({"X": X})["imputation"]
    assert actual.dtype == X.dtype
    np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()

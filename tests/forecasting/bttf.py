"""
Test cases for BTTF forecasting model.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import unittest

import numpy as np
import pytest

from pypots.forecasting import BTTF
from pypots.nn.functional import calc_mse
from pypots.utils.logging import logger
from tests.global_test_config import DATA, FORECASTING_TEST_SET, N_PRED_STEPS


class TestBTTF(unittest.TestCase):
    logger.info("Running tests for a forecasting model BTTF...")

    # initialize a BTTF model
    bttf = BTTF(
        n_steps=DATA["n_steps"] - N_PRED_STEPS,
        n_features=DATA["n_features"],
        pred_step=N_PRED_STEPS,
        rank=2,
        time_lags=[1, 2, 3, 2, 2 + 1, 2 + 2, 3, 3 + 1, 3 + 1],
        burn_iter=2,
        gibbs_iter=2,
        gamma=5,
        multi_step=1,
    )

    @pytest.mark.xdist_group(name="forecasting-bttf")
    def test_0_forecasting(self):
        predictions = self.bttf.predict(FORECASTING_TEST_SET)["forecasting"]
        mse = calc_mse(predictions, FORECASTING_TEST_SET["X_pred"])
        logger.info(f"prediction MSE: {mse}")

    @pytest.mark.xdist_group(name="forecasting-bttf")
    def test_1_forecasts_the_steps_after_the_input(self):
        rng = np.random.RandomState(0)
        t = np.arange(60)[None, :, None] + rng.randint(0, 12, (16, 1, 1))
        wave = np.sin(2 * np.pi * t / 12 + np.arange(2)) + 0.05 * rng.randn(16, 60, 2)
        x = np.where(rng.rand(16, 48, 2) < 0.2, np.nan, wave[:, :48])
        given = x.copy()
        # 10 is no multiple of 4, and gamma * multi_step reaches back further than the input
        for multi_step in (1, 4, 10):
            np.random.seed(0)
            model = BTTF(48, 2, 10, 4, [1, 2, 12], burn_iter=40, gibbs_iter=20, gamma=20, multi_step=multi_step)
            forecast = model.predict({"X": x})["forecasting"]
            assert forecast.shape == (16, 10, 2)
            # the last steps of the input are 0.9 away from these on average
            assert np.abs(forecast - wave[:, 48:58]).mean() < 0.2
        np.testing.assert_array_equal(x, given)


if __name__ == "__main__":
    unittest.main()

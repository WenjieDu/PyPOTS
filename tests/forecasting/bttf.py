"""
Test cases for BTTF forecasting model.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import unittest
from unittest import mock

import numpy as np
import pytest
import torch

from pypots.forecasting import BTTF
from pypots.forecasting.bttf import submodules
from pypots.nn.functional import calc_mse
from pypots.utils.logging import logger
from tests.global_test_config import DATA, FORECASTING_TEST_SET, N_PRED_STEPS


def check_temporal_factors(n_steps, rank, lags):
    """Compare each step's mean and precision with the joint density of the data and the factors, written out."""
    rng = np.random.RandomState(0)
    U, V, X = rng.randn(4, rank), rng.randn(2, rank), rng.randn(n_steps, rank)
    A = 0.3 * rng.randn(rank * len(lags), rank)
    root, eye = rng.randn(rank, rank), np.eye(rank)
    precision = root @ root.T + eye
    seen = rng.rand(4, 2, n_steps) > 0.2
    values = np.where(seen, rng.randn(4, 2, n_steps), 0)
    steps, first = iter(range(n_steps)), max(lags)

    def energy(t, x):
        """-2 log density with x as the factors of step t, up to a constant."""
        Z = X.copy()
        Z[t] = x
        history = (Z[first - lag : n_steps - lag] @ A[k * rank :][:rank] for k, lag in enumerate(lags))
        residual = Z[first:] - sum(history)
        fit = (values - np.einsum("is,js,ts->ijt", U, V, Z)) * seen
        return (fit**2).sum() + (Z[:first] ** 2).sum() + ((residual @ precision) * residual).sum()

    def check(mean, Lambda):
        t = next(steps)
        # a quadratic: central differences are exact
        gradient = [energy(t, mean + e) - energy(t, mean - e) for e in eye]
        hessian = [
            [energy(t, e + f) - energy(t, e - f) - energy(t, f - e) + energy(t, -e - f) for f in eye] for e in eye
        ]
        np.testing.assert_allclose(gradient, 0, atol=1e-8)
        np.testing.assert_allclose(8 * Lambda, hessian, atol=1e-8)
        return mean

    with mock.patch.object(submodules, "mvnrnd_pre", check):
        submodules.sample_factor_x(values, seen * 1.0, lags, U, V, X, A, precision)
    assert next(steps, None) is None


class TestBTTF(unittest.TestCase):
    logger.info("Running tests for a forecasting model BTTF...")

    # initialize a BTTF model
    bttf = BTTF(
        n_steps=DATA["n_steps"] - N_PRED_STEPS,
        n_features=DATA["n_features"],
        pred_step=N_PRED_STEPS,
        rank=2,
        time_lags=[1, 2, 3, 4],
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

    @pytest.mark.xdist_group(name="forecasting-bttf")
    def test_2_temporal_factors_follow_the_joint_density(self):
        for n_steps in (30, 24, 18, 13):  # below 24, steps are among the first and the last 12 at once
            check_temporal_factors(n_steps, rank=3, lags=np.array([1, 2, 12]))

    @pytest.mark.xdist_group(name="forecasting-bttf")
    def test_3_input_shorter_than_twice_the_largest_lag(self):
        t = np.arange(38)[None, :, None] + np.random.RandomState(0).randint(0, 24, (16, 1, 1))
        wave = np.sin(2 * np.pi * t / 24 + np.arange(2))
        for seed in range(3):
            np.random.seed(seed)
            model = BTTF(30, 2, 8, 4, [1, 2, 16], burn_iter=60, gibbs_iter=30, multi_step=8)
            assert np.isfinite(model.predict({"X": wave[:, :30]})["forecasting"]).all()

    @pytest.mark.xdist_group(name="forecasting-bttf")
    def test_4_lists_and_tensors_forecast_as_the_array_does(self):
        X = np.random.RandomState(0).randn(3, 12, 2)
        X[0, 3, 1] = np.nan
        forecasts = []
        for given in (X, X.tolist(), torch.tensor(X)):
            np.random.seed(0)
            model = BTTF(12, 2, 2, 2, [1, 2], burn_iter=3, gibbs_iter=3)
            forecasts.append(model.predict({"X": given})["forecasting"])
        np.testing.assert_array_equal(forecasts[1], forecasts[0])
        np.testing.assert_array_equal(forecasts[2], forecasts[0])


if __name__ == "__main__":
    unittest.main()

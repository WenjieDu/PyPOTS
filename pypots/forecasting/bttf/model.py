"""
The implementation of BTTF (Bayesian Temporal Tensor Factorization) for the partially-observed time-series
forecasting task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import warnings

import numpy as np
import torch

from ..base import BaseForecaster
from .core import BTTF_forecast


class BTTF(BaseForecaster):
    """The implementation of the BTTF model :cite:`chen2021BTMF`.

    From the original paper: BTTF is a Bayesian factorization method for multidimensional time series with missing
    observations. It represents a tensor through latent spatial and temporal factors and places a vector
    autoregressive prior on the temporal factors. Gibbs sampling estimates posterior quantities and supports rolling
    predictions by updating temporal factors as new observations become available.

    See :ref:`hyperparameter-tuning` for common settings.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    pred_step :
        The number of time steps to forecast.

    rank :
        The rank of the low-rank tensor.
        Suggested tuning range: 2 to 16 (log). Use rank at least 2 for the matrix-valued sampler.

    time_lags :
        The time lags.
        Decision parameter: choose positive lags for recurring offsets in the series, each shorter than n_steps minus
        pred_step. Fix this setting before hyperparameter search.

    burn_iter :
        The number of burn-in iterations.
        Decision parameter: choose the burn-in needed for the Gibbs sampler to settle within the inference budget. Fix
        this setting before hyperparameter search.

    gibbs_iter :
        The number of Gibbs iterations.
        Decision parameter: choose the number of retained Gibbs draws for the posterior precision and prediction budget.
        Fix this setting before hyperparameter search.

    gamma :
        The parameter for the prior distribution in the paper.
        Decision parameter: choose the rolling history multiplier so gamma times multi_step stays within the history
        before the forecast tail. Fix this setting before hyperparameter search.

    multi_step :
        The number of time steps to forecast at each iteration.
        Decision parameter: choose a rollout chunk that divides pred_step when the output must match the requested
        horizon exactly. Fix this setting before hyperparameter search.

    device :
        Device setting inherited from the base model. BTTF itself performs forecasting using NumPy
        and SciPy on CPU; CUDA, Ascend NPU, and DDP do not accelerate this algorithm.

    Notes
    -----
    1). ``n_steps`` must be larger than ``pred_step``;

    2). ``n_steps - pred_step`` must be larger than ``max(time_lags)``;


    fit() is unnecessary; predict requires a NumPy array in a dictionary, not a file path. Later rolling blocks
    consume earlier observed tail values; input length minus pred_step must be at least max(time_lags).

    Capabilities
    ------------
    training : fit_free
        No separate fit is required; prediction applies the algorithm to the supplied data.

    channel_mixing : supported
        Joint low-rank tensor factors share temporal information across features and across sample rows.

    covariate_use : unsupported
        All channels are factorized jointly and returned; there is no separate target subset or future covariate
        API.

    input_missingness : unqualified
        No validation-based point-forecast adapter for known future inputs.

    target_subset : unsupported
        All input features. Rolling predictions over the final pred_step positions of X, rounded up to a
        multiple of multi_step.

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        pred_step: int,
        rank: int,
        time_lags: list,
        burn_iter: int,
        gibbs_iter: int,
        gamma: int = 10,
        multi_step: int = 1,
        device: str | torch.device | list | None = None,
    ):
        super().__init__(device)
        self.n_steps = n_steps
        self.n_features = n_features
        self.pred_step = pred_step
        self.multi_step = multi_step
        self.rank = rank
        self.time_lags = np.asarray(time_lags)
        self.burn_iter = burn_iter
        self.gibbs_iter = gibbs_iter
        self.gamma = gamma

    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        """Train the forecaster on the given data.

        Warnings
        --------
        BTTF does not need to run fit().
        Please run func ``forecast()`` directly.

        """
        warnings.warn("Please run func forecast(X) directly.")

    def predict(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
        **kwargs,
    ) -> dict:
        assert not isinstance(test_set, str), (
            "BTTF so far does not accept file input. It needs a specified Dataset class."
        )

        X = test_set["X"]
        X = X.transpose((0, 2, 1))

        pred = BTTF_forecast(
            X,
            X.copy(),
            self.pred_step,
            self.multi_step,
            self.rank,
            self.time_lags,
            self.burn_iter,
            self.gibbs_iter,
            self.gamma,
        )
        forecasting = pred.transpose((0, 2, 1))
        result_dict = {
            "forecasting": forecasting,
        }
        return result_dict

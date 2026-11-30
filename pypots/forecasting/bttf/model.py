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

    time_lags :
        The time lags.

    burn_iter :
        The number of burn-in iterations.

    gibbs_iter :
        The number of Gibbs iterations.

    gamma :
        The parameter for the prior distribution in the paper.

    multi_step :
        The number of time steps to forecast at each iteration.

    device :
        Device setting inherited from the base model. BTTF itself performs forecasting using NumPy
        and SciPy on CPU; CUDA, Ascend NPU, and DDP do not accelerate this algorithm.

    Notes
    -----
    1). ``n_steps`` must be larger than ``pred_step``;

    2). ``n_steps - pred_step`` must be larger than ``max(time_lags)``;


    Capabilities
    ------------
    input_shape : supported, source_inspected
        The dictionary X is transposed from [samples, steps, features] to a three-way tensor before factorization.

        Evidence: ``api=forecasting/bttf/model.py::BTTF``, ``core=forecasting/bttf/core.py::BTTF_forecast``,
        ``initial=forecasting/bttf/core.py::_BTTF``, ``partial=forecasting/bttf/core.py::_BTTF_partial``

    nan_input : supported, source_inspected
        The factorizer masks NaNs and sets them to zero; if no NaN occurs, zero values instead denote missing
        entries.

        Evidence: ``api=forecasting/bttf/model.py::BTTF``, ``core=forecasting/bttf/core.py::BTTF_forecast``,
        ``initial=forecasting/bttf/core.py::_BTTF``, ``partial=forecasting/bttf/core.py::_BTTF_partial``

    physical_time_input : unsupported, source_inspected
        Factorization operates over the ordered time-axis index and integer lag positions.

        Evidence: ``api=forecasting/bttf/model.py::BTTF``, ``core=forecasting/bttf/core.py::BTTF_forecast``,
        ``initial=forecasting/bttf/core.py::_BTTF``, ``partial=forecasting/bttf/core.py::_BTTF_partial``

    time_delta : unsupported, source_inspected
        time_lags selects record offsets in the autoregression; it does not encode supplied physical elapsed times.

        Evidence: ``api=forecasting/bttf/model.py::BTTF``, ``core=forecasting/bttf/core.py::BTTF_forecast``,
        ``initial=forecasting/bttf/core.py::_BTTF``, ``partial=forecasting/bttf/core.py::_BTTF_partial``

    all_empty_window : unknown, documented
        No numerical verification for entirely unobserved tensors.

        Evidence: none

    variable_length_padding : unknown, documented
        No ragged-batch contract is established for the dense NumPy tensor.

        Evidence: none

    quality_on_irregular_data : unknown, documented
        No irregular-sampling quality evaluation was performed.

        Evidence: none

    channel_mixing : supported, source_inspected
        Joint low-rank tensor factors share temporal information across features and across sample rows.

        Evidence: ``api=forecasting/bttf/model.py::BTTF``, ``core=forecasting/bttf/core.py::BTTF_forecast``,
        ``initial=forecasting/bttf/core.py::_BTTF``, ``partial=forecasting/bttf/core.py::_BTTF_partial``

    covariate_use : unsupported, source_inspected
        All channels are factorized jointly and returned; there is no separate target subset or future covariate
        API.

        Evidence: ``api=forecasting/bttf/model.py::BTTF``, ``core=forecasting/bttf/core.py::BTTF_forecast``,
        ``initial=forecasting/bttf/core.py::_BTTF``, ``partial=forecasting/bttf/core.py::_BTTF_partial``

    Profile details
    ---------------
    inputs.container
        "dict containing a NumPy array X; file paths are rejected."

    inputs.targets
        "No supervised X_pred or fit step; predict uses a rolling held-out tail of the supplied X."

    inputs.sequence_length
        "Input length minus pred_step must be at least max(time_lags); factorization uses actual X length."

    outputs.description
        "forecasting: [samples, ceil(pred_step / multi_step) * multi_step, features]"

    outputs.time_meaning
        "Rolling predictions for the supplied window's final pred_step positions; later rounds consume earlier
        observed tail values."

    limitations.omit
        [4]

    limitations.add
        ["This is not an exclusively future-beyond-X forecast: BTTF_forecast starts at T - pred_step and updates
        with observed tail records.", "The returned horizon is rounded up to a multiple of multi_step; no final
        truncation is applied.", "Zero is treated as missing when a factorization input contains no NaN. Negative
        predictions are clipped in the initial factorization."]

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

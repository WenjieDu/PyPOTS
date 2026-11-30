"""
The implementation of LOCF (Last Observed Carried Forward) for the partially-observed time-series imputation task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import warnings

import h5py
import numpy as np
import torch

from ..base import BaseImputer
from .core import locf_numpy, locf_torch


class LOCF(BaseImputer):
    """LOCF (Last Observed Carried Forward) imputation method. A naive imputation method that fills missing values
    with the last observed value. When time-series data gets inverse on the time dimension, this method can also be
    seen as NOCB (Next Observation Carried Backward). Simple but commonly used in practice.

    Parameters
    ----------
    first_step_imputation : str, default='zero'
        With LOCF, the observed values are carried forward to impute the missing ones. But if the first value
        is missing, there is no value to carry forward. This parameter is used to determine the strategy to
        impute the missing values at the beginning of the time-series sequence after LOCF is applied.
        It can be one of ['backward', 'zero', 'median', 'nan'].
        If 'nan', the missing values at the sequence beginning will be left as NaNs.
        If 'zero', the missing values at the sequence beginning will be imputed with 0.
        If 'backward', the missing values at the beginning of the time-series sequence will be imputed with the
        first observed value in the sequence, i.e. the first observed value will be carried backward to impute
        the missing values at the beginning of the sequence. This method is also known as NOCB (Next Observation
        Carried Backward). If 'median', the missing values at the sequence beginning will be imputed with the overall
        median values of features in the dataset.
        If `first_step_imputation` is not "nan", if missing values still exist (this is usually caused by whole feature
        missing) after applying `first_step_imputation`, they will be filled with 0.

    device :
        Device selection passed to the PyPOTS base class. Imputation itself runs in NumPy for a NumPy input
        or on the input tensor's device for a PyTorch input.

    Capabilities
    ------------
    input_shape : supported, source_inspected
        Requires 3D [samples, steps, features]. Carries each feature along its sample time axis; there is no trained
        length or feature-count constraint.

        Evidence: ``api=imputation/locf/model.py::LOCF``, ``algorithm=imputation/locf/core.py::locf_numpy``

    nan_input : supported, source_inspected
        NaN is filled along each sample/feature time axis. Public default first_step_imputation is zero; the helper
        default is backward. Leading/all-missing values depend on the selected policy.

        Evidence: ``api=imputation/locf/model.py::LOCF``, ``algorithm=imputation/locf/core.py::locf_numpy``

    physical_time_input : unsupported, source_inspected
        Ordered record positions; neither fit/predict nor the inspected data path consumes actual timestamps or
        physical deltas.

        Evidence: ``api=imputation/locf/model.py::LOCF``, ``algorithm=imputation/locf/core.py::locf_numpy``

    time_delta : unsupported, source_inspected
        No public input for user-supplied physical deltas; positions are not elapsed time.

        Evidence: ``api=imputation/locf/model.py::LOCF``, ``algorithm=imputation/locf/core.py::locf_numpy``

    all_empty_window : unknown, source_inspected
        No local numerical/runtime evaluation for entirely unobserved windows; accepted shape does not establish
        finite useful outputs.

        Evidence: none

    variable_length_padding : unknown, source_inspected
        NaN/missing masks are not a verified ragged-length contract; fixed-length tensor input is documented.

        Evidence: none

    quality_on_irregular_data : unknown, source_inspected
        No model was constructed, fitted or predicted for this profile. Source inspection does not establish
        accuracy or robustness.

        Evidence: none

    Profile details
    ---------------
    inputs.ordered_features
        "Features are independently carried along each sample time axis; preserve their semantic names/order in any
        surrounding data contract."

    inputs.sequence_length
        "Requires 3D [samples, steps, features]; no learned sequence length or feature-count constraint."

    limitations.omit
        [4]

    io
        {"fit": {"train_keys": [], "validation_keys": []}}

    """

    def __init__(
        self,
        first_step_imputation: str = "zero",
        device: str | torch.device | list | None = None,
    ):
        super().__init__(device=device)
        assert first_step_imputation in ["nan", "zero", "backward", "median"]
        self.first_step_imputation = first_step_imputation

    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        """Train the imputer on the given data.

        Warnings
        --------
        LOCF does not need to run fit().
        Please run func ``predict()`` directly.

        """
        warnings.warn(
            "LOCF (Last Observed Carried Forward) imputation class has no parameter to train. "
            "Please run func `predict()` directly."
        )

    def predict(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
        **kwargs,
    ) -> dict:

        if isinstance(test_set, str):
            with h5py.File(test_set, "r") as f:
                X = f["X"][:]
        else:
            X = test_set["X"]

        assert len(X.shape) == 3, (
            f"Input X should have 3 dimensions [n_samples, n_steps, n_features], but the actual shape of X: {X.shape}"
        )
        if isinstance(X, list):
            X = np.asarray(X)

        if isinstance(X, np.ndarray):
            imputed_data = locf_numpy(X, self.first_step_imputation)
        elif isinstance(X, torch.Tensor):
            imputed_data = locf_torch(X, self.first_step_imputation)
        else:
            raise TypeError(f"X must be type of list/np.ndarray/torch.Tensor, but got {type(X)}")

        result_dict = {
            "imputation": imputed_data,
        }
        return result_dict

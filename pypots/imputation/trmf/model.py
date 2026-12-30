"""
The implementation of TRMF for the partially-observed time-series imputation task,
which is mainly based on the implementation of TRMF in https://github.com/SemenovAlex/trmf/blob/master/trmf.py

"""

# Created by Jun Wang <jwangfx@connect.ust.hk> and Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import numpy as np
import torch
from pygrinder import fill_and_get_mask_numpy

from ...data import inverse_sliding_window
from ...data.dataset.base import BaseDataset
from ...utils.logging import logger
from ...utils.refusals import refusal
from ..base import BaseImputer
from .core import _TRMF
from .data import DatasetForTRMF


class TRMF(BaseImputer):
    """Temporal Regularized Matrix Factorization (TRMF) imputation method.

    From the original paper: Temporal regularized matrix factorization jointly learns latent factors and temporal
    dependencies for high-dimensional time series. An autoregressive regularizer captures dependencies among latent
    temporal factors. The learned factors support both future prediction and reconstruction of missing observations.

    After fitting, save the variable factors and autoregressive weights with their ordered lags.
    Call ``load`` on a TRMF instance with matching settings. Each prediction estimates the latent
    series for its own input length. Keep the same variables in the same order.

    See :ref:`hyperparameter-tuning` for common settings.

    Parameters
    ----------

    lags : array-like, shape (n_lags,)
        Set of lag indices to use in model.
        Decision parameter: choose positive lags tied to recurring offsets in the unfolded training series and shorter
        than that series. Fix this setting before hyperparameter search.

    K : int
        Length of latent embedding dimension
        Suggested tuning range: 2 to 16 (log).

    lambda_f : float
        Regularization parameter used for matrix F.
        Suggested tuning range: 0.01 to 10 (log).

    lambda_x : float
        Regularization parameter used for matrix X.
        Suggested tuning range: 0.01 to 10 (log).

    lambda_w : float
        Regularization parameter used for matrix W.
        Suggested tuning range: 0.01 to 10 (log).

    alpha : float
        Regularization parameter used for make the sum of lag coefficient close to 1.
        That helps to avoid big deviations when forecasting.
        Suggested tuning range: 0.01 to 10 (log).

    eta : float
        Regularization parameter used for X when undercovering autoregressive dependencies.
        Suggested tuning range: 0.01 to 10 (log).

    max_iter : int
        Number of iterations of updating matrices F, X and W.
        Decision parameter: choose an iteration limit that allows the alternating solver to converge within the
        prediction budget. Fix this setting before hyperparameter search.

    F_step : float
        Step of gradient descent when updating matrix F, at most. It is shortened where the data would make it diverge.
        Suggested tuning range: 1e-4 to 1e-2 (log).

    X_step : float
        Step of gradient descent when updating matrix X, at most. It is shortened where the data would make it diverge.
        Suggested tuning range: 1e-4 to 1e-2 (log).

    W_step : float
        Step of gradient descent when updating matrix W, at most. It is shortened where the data would make it diverge.
        Suggested tuning range: 1e-4 to 1e-2 (log).

    saving_path :
        The path for automatically saving model checkpoints and tensorboard files (i.e. loss values recorded during
        training into a tensorboard file). Will not save if not given.

    model_saving_strategy :
        The strategy to save model checkpoints. It has to be one of [None, "best", "better", "all"].
        No model will be saved when it is set as None.
        The "best" strategy will only automatically save the best model after the training finished.
        The "better" strategy will automatically save the model during training whenever the model performs
        better than in previous epochs.
        The "all" strategy will save every model after each epoch training.

    verbose :
        Whether to print out the training logs during the training process.

    Notes
    -----
    Prediction joins all given samples into one series and estimates its latent factors together, so an imputation can
    change with the other samples of the test set.
    """

    def __init__(
        self,
        lags,
        K,
        lambda_f,
        lambda_x,
        lambda_w,
        alpha,
        eta,
        max_iter=3000,
        F_step=0.001,
        X_step=0.001,
        W_step=0.001,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
    ):
        super().__init__(
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )

        self._fitted = False
        self.model = _TRMF(
            lags,
            K,
            lambda_f,
            lambda_x,
            lambda_w,
            alpha,
            eta,
            max_iter,
            F_step,
            X_step,
            W_step,
        )

        logger.warning(
            "‼️Note that, as a traditional matrix factorization function, TRMF does not support validation set. "
            "Also, it only accepts 2-dim (time dim, feature dim) time series data, hence PyPOTS auto runs "
            "inverse_sliding_window func for your input in the unified format with 3-dim (sample dim, time dim, "
            "feature dim) and it assumes your samples window_len == sliding_len. If you generate samples "
            "using sliding_window func with window_len != sliding_len, it may produce non-ideal results."
        )

    def _organize_content_to_save(self):
        if not self._fitted:
            raise ValueError("TRMF has no fitted factors. Run fit again before saving.")
        backbone = self.model.backbone
        return {
            "model_state_dict": {
                "F": torch.as_tensor(backbone.F, dtype=torch.float64),
                "W": torch.as_tensor(backbone.W, dtype=torch.float64),
                "lags": torch.as_tensor(backbone.lags, dtype=torch.int64),
            }
        }

    def _apply_checkpoint(self, loaded_file):
        state = loaded_file.get("model_state_dict") if isinstance(loaded_file, dict) else None
        if not isinstance(state, dict) or set(state) != {"F", "W", "lags"}:
            raise refusal(
                ValueError("TRMF requires F, W and ordered lags. Run fit again and save a new checkpoint."),
                "ARTIFACT_PAYLOAD_INVALID",
            )
        backbone = self.model.backbone
        F, W, lags = state["F"], state["W"], state["lags"]
        if (
            not all(isinstance(t, torch.Tensor) for t in (F, W, lags))
            or F.dtype != torch.float64
            or W.dtype != torch.float64
            or F.ndim != 2
            or F.shape[0] == 0
            or F.shape[1] != backbone.K
            or W.shape != (backbone.K, backbone.L)
            or lags.dtype != torch.int64
            or not torch.equal(lags, torch.as_tensor(backbone.lags))
            or not torch.isfinite(F).all()
            or not torch.isfinite(W).all()
        ):
            raise refusal(ValueError("Invalid TRMF factors or mismatched ordered lags."), "ARTIFACT_PAYLOAD_INVALID")

        factors, weights = F.numpy().copy(), W.numpy().copy()
        # The NumPy factors are handled here. The base restores metadata and evaluation mode.
        super()._apply_checkpoint({**loaded_file, "model_state_dict": {}})
        backbone.F, backbone.W, backbone.N = factors, weights, factors.shape[0]
        backbone.X = backbone.Y = backbone.mask = backbone.T = None
        self._fitted = True

    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        train_dataset = DatasetForTRMF(train_set)
        if val_set is not None:
            logger.warning("‼️ TRMF does not support validation set. The provided val_set will be ignored.")

        # Step 2: train the model and freeze it
        X = train_dataset.fetch_entire_dataset()["X"]
        if isinstance(X, list):
            X = np.asarray(X)
        X = inverse_sliding_window(X, train_dataset.n_steps)
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        X, missing_mask = fill_and_get_mask_numpy(X)

        inputs = {
            "X": X,
            "missing_mask": missing_mask,
        }

        self._fitted = False
        self.model(inputs)
        self._fitted = True

        # Step 3: save the model if necessary
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    def predict(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
        **kwargs,
    ) -> dict:
        self.model.eval()  # set the model to evaluation mode
        # Step 1: wrap the input data with classes Dataset and DataLoader
        test_dataset = BaseDataset(
            test_set,
            return_X_ori=False,
            return_X_pred=False,
            return_y=False,
            file_type=file_type,
        )

        X = test_dataset.fetch_entire_dataset()["X"]
        if isinstance(X, list):
            X = np.asarray(X)
        X_shape = tuple(X.shape)
        X = inverse_sliding_window(X, test_dataset.n_steps)
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        X, missing_mask = fill_and_get_mask_numpy(X)
        inputs = {
            "X": X,
            "missing_mask": missing_mask,
        }

        if self._fitted and X.shape[1] != self.model.backbone.N:
            raise ValueError("TRMF requires the same variables in the same order as during fit.")

        # Step 3: output collection and return
        results = self.model(inputs, fit=False)
        imputation = results["imputed_data"].reshape(X_shape)  # the samples follow one another without overlap
        result_dict = {
            "imputation": imputation,
        }

        return result_dict

    def impute(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
        **kwargs,
    ) -> np.ndarray:
        result_dict = self.predict(test_set, file_type=file_type)
        return result_dict["imputation"]

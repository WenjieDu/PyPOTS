"""LIFTS for partially observed time-series imputation."""

# Created by Sanyou Wu <sw4180@cumc.columbia.edu>
# License: BSD-3-Clause

from __future__ import annotations

from torch.utils.data import DataLoader

from ...data.checking import key_in_data_set
from ...data.dataset import BaseDataset
from ...nn.modules.lifts.initialization import LIFTSInitializationMixin
from ...nn.modules.lifts.training import ReferenceTrainingMixin
from ...utils.artifact_capture import capture_constructor
from ..base import BaseNNImputer
from .core import _LIFTS


class LIFTS(ReferenceTrainingMixin, LIFTSInitializationMixin, BaseNNImputer):
    """Latent-driven Imputation and Forecasting in Time Series :cite:`wu2026lifts`.

    From the original paper: LIFTS jointly models complete trajectories and their observation masks with a shared
    latent dynamic process. A forward filtering mechanism estimates latent states and generates forecasts. A
    backward smoothing mechanism generates conditional multiple imputations, with training based on a masked energy
    score and self-masking.

    See :ref:`hyperparameter-tuning` for common settings.

    Parameters
    ----------
    n_steps : int
        Number of time steps in each input sequence. Inputs use
        [n_samples, n_steps, n_features] with NaN for missing entries.
    n_features : int
        Number of feature channels per input time step.
    d_latent : int, optional
        Latent dimension. Defaults to n_features for n_features <= 50,
        otherwise max(50, n_features // 2), rounding the half down.
        Suggested tuning range: 4 to 32 (log). Choose a positive integer.
    d_model : int
        Hidden width of the filter. It must be divisible by n_heads.
    n_heads : int
        Number of attention heads. Each head's width (d_model / n_heads)
        must be even for rotary embeddings.
    d_ffn : int
        Hidden width of the feed-forward network in each filter block.
    n_layers : int
        Number of filter blocks.
    n_inner_layers : int
        Number of shared-weight applications per filter block.
        Suggested tuning range: 1 to 4 (linear).
    self_mask_rate : float
        Probability of hiding an observed entry for the auxiliary objective.
        Suggested tuning range: 0.1 to 0.4 (linear). Keep strictly between 0 and 1.
    self_mask_weight : float
        Weight of the self-masked imputation objective in the joint training loss.
        Suggested tuning range: 0.5 to 8 (log). Keep positive and finite.
    mask_weight : float
        Weight of the observation-mask distance in the forecast training objective.
        Suggested tuning range: 0.1 to 2 (log). Keep nonnegative and finite.
    n_sampling_times_train : int
        Monte Carlo repetitions for the forecast training objective (default 1).
        Decision parameter: choose the repetition count for the precision and training cost of the energy estimate. Fix
        this setting before hyperparameter search.
    lambda_enc : float
        Encoder calibration weight; this faithful default path supports 0 only.
    batch_size : int
        Number of sequences per training batch.
    epochs : int
        Number of training epochs. Original LIFTS runs all of them.
    patience : int, optional
        Retained for API compatibility. The LIFTS training schedule ignores it.
    training_time_limit : int, optional
        Wall-clock training limit in seconds, checked after every epoch. Once reached, training stops and the
        best eligible checkpoint so far is kept (or the lowest-loss epoch if none is eligible yet). None disables it.
    validation_metric : Criterion or type
        Retained for API compatibility; checkpoints follow original training loss.
    optimizer : Optimizer or type
        PyPOTS optimizer; defaults to Adam with learning rate 0.001.
    num_workers : int
        Data-loader workers; zero loads in the main process.
    device : str, torch.device, list, optional
        Device(s) supported by PyPOTS; defaults to CUDA if available, else CPU.
    saving_path : str, optional
        Directory for checkpoints and TensorBoard logs.
    model_saving_strategy : str, optional
        One of None, 'best', 'better', or 'all'.
    verbose : bool
        Whether to print training logs.
    apply_nonstationary_norm : bool
        Whether to remove the mean and standard deviation of each input window before the network and to restore
        them in its output. See :ref:`window-normalization`, and use one value for all models of a comparison.
        Decision parameter: choose True when the windows have different levels or scales, and False when a level or
        scale tells the model something it needs. If uncertain, compare both on validation data before searching
        other settings.

    Notes
    -----
    Implements the reference default joint-training configuration (v1 filter,
    v1 smoother, v2 decoder, MLP emissions), using the original joint-training
    schedule, a single Adam optimizer, and training-loss checkpoint selection.
    Optional research variants and encoder calibration are not included. Standardize inputs using training-only statistics before
    fitting, as with other PyPOTS models. The estimator does not normalize data
    unless ``apply_nonstationary_norm`` is True.
    """

    _lifts_core = _LIFTS

    def _assemble_input_for_training(self, data):
        _, X, mask = self._send_data_to_given_device(data)
        return {"X": X, "missing_mask": mask}

    def _assemble_input_for_validating(self, data):
        _, X, mask, X_ori, indicating_mask = self._send_data_to_given_device(data)
        return {"X": X, "missing_mask": mask, "X_ori": X_ori, "indicating_mask": indicating_mask}

    def _assemble_input_for_testing(self, data):
        return self._assemble_input_for_training(data)

    def _make_dataset(self, data, file_type, validating=False, predicting=False):
        dataset = BaseDataset(
            data,
            return_X_ori=validating,
            return_X_pred=False,
            return_y=False,
            file_type=file_type,
        )
        if dataset.n_samples < 1 or (dataset.n_steps, dataset.n_features) != (self.n_steps, self.n_features):
            raise ValueError("X must be nonempty with shape [n_samples, n_steps, n_features].")
        return dataset

    def fit(self, train_set, val_set=None, file_type="hdf5"):
        """Run all epochs; select minimum training joint loss after the first quarter.

        val_set is checked for API compatibility but never selects the checkpoint.
        """
        train_dataset = self._make_dataset(train_set, file_type)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            if not key_in_data_set("X_ori", val_set):
                raise ValueError("val_set must contain 'X_ori' for validation.")
            val_dataset = self._make_dataset(val_set, file_type, validating=True)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )
        self._train_model(train_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    def predict(self, test_set, file_type="hdf5", n_sampling_times=100):
        """Return point estimates and Monte Carlo samples.

        imputation has shape [batch, n_steps, n_features];
        imputation_samples adds a sample axis after batch. Point estimates
        are means of these samples. By default, generate 100 samples.
        Data must be standardized using training-only statistics.
        """
        self._make_dataset(test_set, file_type, predicting=True)
        return super().predict(test_set, file_type, n_sampling_times=n_sampling_times)

    def forecast_in_sample(self, test_set, file_type="hdf5", n_sampling_times=100):
        """Return the original in-sample one-step forecasts from the same fitted model.

        Inputs use [N, T, P], with NaN for missing values, and must use the
        training-set standardization. At position t, predictions condition
        only on positions before t; position zero uses the learned prior.
        Observed target values are not copied into the predictions.

        Returns a dictionary with ``forecasting`` [N,T,P] (sample means) and
        ``forecasting_samples`` [N,M,T,P], with M=100 by default. No additional
        fitting or future targets are needed. The output covers the input
        time positions, rather than extending the forecast horizon.

        A model with ``apply_nonstationary_norm=True`` refuses this call.
        """
        if self.apply_nonstationary_norm:
            raise ValueError(
                "forecast_in_sample predicts each step from the steps before it, but apply_nonstationary_norm=True takes "
                "the mean and standard deviation from the whole window, which includes later steps. Create and train "
                "LIFTS with apply_nonstationary_norm=False to use it."
            )
        self._make_dataset(test_set, file_type, predicting=True)
        return super().predict(test_set, file_type, n_sampling_times=n_sampling_times, in_sample_forecasting=True)


# The class inherits its constructor, so BaseModel does not record the settings by itself.
capture_constructor(LIFTS, registered=True)

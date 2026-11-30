"""LIFTS for partially observed time-series forecasting."""

# Created by Sanyou Wu <sw4180@cumc.columbia.edu>
# License: BSD-3-Clause

from __future__ import annotations

from torch.utils.data import DataLoader

from ...data.checking import key_in_data_set
from ...data.dataset import BaseDataset
from ...nn.modules.lifts.initialization import LIFTSInitializationMixin
from ...nn.modules.lifts.training import ReferenceTrainingMixin
from ..base import BaseNNForecaster
from .core import _LIFTS


class LIFTS(ReferenceTrainingMixin, LIFTSInitializationMixin, BaseNNForecaster):
    """Latent-driven Imputation and Forecasting in Time Series :cite:`wu2026lifts`.

    Parameters
    ----------
    n_steps : int
        Number of time steps in each input sequence. Inputs use
        [n_samples, n_steps, n_features] with NaN for missing entries.
    n_features : int
        Number of feature channels per input time step.
    n_pred_steps : int
        Number of future steps. Forecasts have the same features as the input.
        X_pred is checked for API compatibility; the original training objective
        uses X only. Forecast prediction does not require X_pred.
    d_latent : int, optional
        Latent dimension. Defaults to n_features for n_features <= 50,
        otherwise max(50, n_features // 2), rounding the half down.
    d_model, n_heads, d_ffn : int
        Hidden width, attention heads, and feed-forward width. Each head's
        width (d_model / n_heads) must be even for rotary embeddings.
    n_layers, n_inner_layers : int
        Number of filter blocks and shared-weight applications per block.
    self_mask_rate : float
        Probability of hiding an observed entry for the auxiliary objective.
    self_mask_weight, mask_weight : float
        Weights for self-masked imputation and observation-mask prediction.
    n_sampling_times_train : int
        Monte Carlo repetitions for the forecast training objective (default 1).
    lambda_enc : float
        Encoder calibration weight; this faithful default path supports 0 only.
    batch_size, epochs, patience : int
        Training batch size and epoch count. Original LIFTS runs all epochs;
        patience is retained for API compatibility and does not stop training.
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

    Notes
    -----
    Implements the reference default joint-training configuration (v1 filter,
    v1 smoother, v2 decoder, MLP emissions), using the original joint-training
    schedule, a single Adam optimizer, and training-loss checkpoint selection.
    Optional research variants and encoder calibration are not included. Standardize inputs using training-only statistics before
    fitting, as with other PyPOTS models. The estimator does not normalize data.

    Capabilities
    ------------
    input_shape : supported, source_inspected
        X and X_pred shapes are validated against n_steps, n_pred_steps and the same n_features.

        Evidence: ``api=forecasting/lifts/model.py::LIFTS``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=forecasting/lifts/core.py::_LIFTS``

    nan_input : supported, source_inspected
        BaseDataset fills NaNs; the filter substitutes noise at missing entries and embeds values together with the
        observation mask.

        Evidence: ``api=forecasting/lifts/model.py::LIFTS``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/lifts/core.py::_LIFTS``,
        ``backbone=nn/modules/lifts/backbone.py::BackboneLIFTS``, ``filter=nn/modules/lifts/layers.py::SSM_Filter``,
        ``emission=nn/modules/lifts/layers.py::SSM_Out_Fx_MLP``,
        ``transition=nn/modules/lifts/layers.py::SSM_Transition_G``

    physical_time_input : unsupported, source_inspected
        The filter uses rotary record positions; fit and predict assemble no user timestamps.

        Evidence: ``api=forecasting/lifts/model.py::LIFTS``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/lifts/core.py::_LIFTS``,
        ``backbone=nn/modules/lifts/backbone.py::BackboneLIFTS``, ``filter=nn/modules/lifts/layers.py::SSM_Filter``,
        ``emission=nn/modules/lifts/layers.py::SSM_Out_Fx_MLP``,
        ``transition=nn/modules/lifts/layers.py::SSM_Transition_G``

    time_delta : unsupported, source_inspected
        The latent transition rolls forward one record step at a time without user-provided deltas.

        Evidence: ``api=forecasting/lifts/model.py::LIFTS``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/lifts/core.py::_LIFTS``,
        ``backbone=nn/modules/lifts/backbone.py::BackboneLIFTS``, ``filter=nn/modules/lifts/layers.py::SSM_Filter``,
        ``emission=nn/modules/lifts/layers.py::SSM_Out_Fx_MLP``,
        ``transition=nn/modules/lifts/layers.py::SSM_Transition_G``

    all_empty_window : unknown, documented
        No numerical verification for entirely unobserved histories.

        Evidence: none

    variable_length_padding : unknown, documented
        The wrapper explicitly validates fixed history shape; no ragged-batch contract is established.

        Evidence: none

    quality_on_irregular_data : unknown, documented
        No irregular-sampling quality evaluation was performed.

        Evidence: none

    channel_mixing : supported, source_inspected
        SSM_Filter densely embeds concatenated values and masks into a shared latent state; emissions decode all
        channels.

        Evidence: ``api=forecasting/lifts/model.py::LIFTS``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/lifts/core.py::_LIFTS``,
        ``backbone=nn/modules/lifts/backbone.py::BackboneLIFTS``, ``filter=nn/modules/lifts/layers.py::SSM_Filter``,
        ``emission=nn/modules/lifts/layers.py::SSM_Out_Fx_MLP``,
        ``transition=nn/modules/lifts/layers.py::SSM_Transition_G``

    covariate_use : unsupported, source_inspected
        All features are jointly forecast; no separate target subset or future covariate input is available.

        Evidence: ``api=forecasting/lifts/model.py::LIFTS``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/lifts/core.py::_LIFTS``,
        ``backbone=nn/modules/lifts/backbone.py::BackboneLIFTS``, ``filter=nn/modules/lifts/layers.py::SSM_Filter``,
        ``emission=nn/modules/lifts/layers.py::SSM_Out_Fx_MLP``,
        ``transition=nn/modules/lifts/layers.py::SSM_Transition_G``

    Profile details
    ---------------
    inputs.targets
        "X_pred [samples, n_pred_steps, n_features] required for fit/validation API; original joint training
        objective uses X only."

    outputs.description
        "forecasting: [samples, n_pred_steps, n_features]; forecasting_samples: [samples, n_sampling_times,
        n_pred_steps, n_features]"

    limitations.add
        ["Standardize with training-only statistics; estimator does not normalize inputs.", "Checkpoint selection
        follows original training loss rather than validation score."]

    """

    _lifts_core = _LIFTS

    def __init__(self, n_steps: int, n_features: int, n_pred_steps: int, **kwargs):
        self.n_pred_steps = n_pred_steps
        super().__init__(n_steps, n_features, **kwargs)

    def _make_dataset(self, data, file_type, validating=False, predicting=False):
        dataset = BaseDataset(
            data,
            return_X_ori=False,
            return_X_pred=not predicting,
            return_y=False,
            file_type=file_type,
        )
        if dataset.n_samples < 1 or (dataset.n_steps, dataset.n_features) != (self.n_steps, self.n_features):
            raise ValueError("X must be nonempty with shape [n_samples, n_steps, n_features].")
        if not predicting and (dataset.n_pred_steps, dataset.n_pred_features) != (
            self.n_pred_steps,
            self.n_features,
        ):
            raise ValueError("X_pred must have shape [n_samples, n_pred_steps, n_features].")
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
            if not key_in_data_set("X_pred", val_set):
                raise ValueError("val_set must contain 'X_pred' for validation.")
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

        forecasting has shape [batch, n_pred_steps, n_features];
        forecasting_samples adds a sample axis after batch. Point estimates
        are means of these samples. By default, generate 100 samples.
        Data must be standardized using training-only statistics.
        """
        self._make_dataset(test_set, file_type, predicting=True)
        return super().predict(test_set, file_type, n_sampling_times=n_sampling_times)

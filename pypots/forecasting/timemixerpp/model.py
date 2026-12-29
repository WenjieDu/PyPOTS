"""
The implementation of TimeMixer++ for the partially-observed time-series forecasting task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from ...nn.functional.normalization import resolve_use_norm
from ...nn.modules.loss import MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNForecaster
from .core import _TimeMixerPP


class TimeMixerPP(BaseNNForecaster):
    """The PyTorch implementation of the TimeMixer++ forecasting model :cite:`wang2025timemixerpp`.

    From the original paper: TimeMixer++ processes time series at several temporal scales. It transforms the series
    into time images at multiple resolutions, then separates seasonal and trend information with attention. Mixing
    across scales and resolutions supports task-specific predictive heads.

    See :ref:`hyperparameter-tuning` for common settings.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_pred_steps :
        The number of steps in the forecasting time series.

    n_pred_features :
        The number of forecast target features. With ``channel_independence=True`` (the default), TimeMixer++
        forecasts every input channel and returns the first ``n_pred_features`` of them, so the target features
        must be the first columns of ``X``; its coarse-scale channel-mixing attention still lets the other input
        channels affect the target forecasts. With ``channel_independence=False``, it projects the channel-
        mixing representation to ``n_pred_features`` outputs.

    term :
        The forecasting term, which can be either 'long' or 'short'.

    n_layers :
        The number of layers in the TimeMixer++ model.

    d_model :
        The dimension of the model.

    d_ffn :
        The dimension of the feed-forward network.

    top_k :
        The number of top-k amplitude values to be selected to obtain the most significant frequencies.
        Suggested tuning range: 1 to 6 (linear). Start within the non-DC bin count at the coarsest scale.

    n_heads :
        The head number of full attention in the model.
        Only works if channel_mixing is True.

    n_kernels :
        num_kernels for Inception module.
        Suggested tuning range: 2 to 6 (linear).

    dropout :
        The dropout rate for the model.

    channel_mixing :
        Whether to apply channel mixing in the model.
        Decision parameter: choose True when separately encoded channels should interact at the coarsest scale and the
        head width is positive. If uncertain, compare fixed alternatives on validation data before searching other
        settings.

    channel_independence :
        Whether to use channel independence in the model.
        Decision parameter: choose True when channels should be encoded separately based on their relationships. If
        uncertain, compare fixed alternatives on validation data before searching other settings.

    downsampling_layers :
        The number of downsampling layers in the model.
        Decision parameter: choose a scale depth that leaves enough time steps for the coarsest stage. Fix this setting
        before hyperparameter search.

    downsampling_window :
        Stride of the learned temporal convolution shared across scales. TimeMixer++ uses 2 (Eq. 1).
        Decision parameter: keep 2 to halve the length at each scale and check the resulting coarsest length.

    apply_nonstationary_norm :
        Whether to remove the mean and standard deviation of each input window before the network and to restore
        them in its output. See :ref:`window-normalization`, and use one value for all models of a comparison.
        Decision parameter: choose True when the windows have different levels or scales, and False when a level or
        scale tells the model something it needs. If uncertain, compare both on validation data before searching
        other settings.
        The official code normalizes the window. Set it to True to follow the authors.

    use_norm :
        The former name of ``apply_nonstationary_norm``, which still works. None leaves the choice to the latter.

    batch_size :
        The batch size for training and evaluating the model.

    epochs :
        The number of epochs for training the model.

    patience :
        The patience for the early-stopping mechanism. Given a positive integer, the training process will be
        stopped when the model does not perform better after that number of epochs.
        Leaving it default as None will disable the early-stopping.

    training_time_limit :
        The wall-clock training limit in seconds, checked at the end of every epoch. Once reached, training stops
        and the best model so far is kept, like early stopping. Leaving it default as None disables the limit.

    training_loss:
        The customized loss function designed by users for training the model.
        If not given, will use the default loss as claimed in the original paper.

    validation_metric:
        The customized metric function designed by users for validating the model.
        If not given, will use the default MSE metric.

    optimizer :
        The optimizer for model training.
        If not given, will use a default Adam optimizer.

    num_workers :
        The number of subprocesses to use for data loading.
        `0` means data loading will be in the main process, i.e. there won't be subprocesses.

    device :
        The device for the model to run on, as a string, a :class:`torch.device` object, or a list of them.
        If None, PyPOTS selects CUDA, then Ascend NPU, then CPU, depending on availability.
        Use ``"cuda:0"``, ``"npu:0"``, or ``"cpu"`` to select a specific backend/device.
        Ascend NPU requires a compatible torch-npu and CANN environment; model and operator support may vary.
        For compatible neural-network models, a CUDA device list uses DataParallel; for DDP training,
        pass a single device per process and use :func:`pypots.utils.distributed.run_ddp_fit`.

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
    The periods come from the spectrum averaged over the whole batch, as in the official code, so a prediction can
    change with the other samples of its batch. Set ``model.batch_size = 1`` before predicting to avoid that.

    Capabilities
    ------------
    training : from_scratch
        Fit learns model parameters from the supplied training data.

    channel_mixing : configurable
        Joint embedding mixes channels when channel_independence=False; otherwise channel_mixing=True enables
        coarse-scale cross-channel attention.

    covariate_use : configurable
        Non-target history may affect forecasts with channel_independence=False or channel_mixing=True; otherwise
        channels are isolated.

    input_missingness : configurable
        With apply_nonstationary_norm=True the observation mask only sets the normalization statistics; otherwise it is
        ignored.

    target_subset : supported
        Leading n_pred_features input channels in independent mode. Joint mode projects to n_pred_features
        supervised outputs.

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_pred_steps: int,
        n_pred_features: int,
        term: str,
        n_layers: int,
        d_model: int,
        d_ffn: int,
        top_k: int,
        n_heads: int,
        n_kernels: int,
        dropout: float = 0,
        channel_mixing: bool = True,
        channel_independence: bool = True,
        downsampling_layers: int = 3,
        downsampling_window: int = 2,
        use_norm: bool | None = None,
        batch_size: int = 32,
        epochs: int = 100,
        patience: int | None = None,
        training_time_limit: int | None = None,
        training_loss: Criterion | type = MSE,
        validation_metric: Criterion | type = MSE,
        optimizer: Optimizer | type = Adam,
        num_workers: int = 0,
        device: str | torch.device | list | None = None,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
        apply_nonstationary_norm: bool = False,
    ):
        super().__init__(
            training_loss=training_loss,
            validation_metric=validation_metric,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            training_time_limit=training_time_limit,
            num_workers=num_workers,
            device=device,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )

        self.n_steps = n_steps
        self.n_features = n_features
        self.n_pred_steps = n_pred_steps
        self.n_pred_features = n_pred_features
        self.term = term
        self.n_layers = n_layers
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.top_k = top_k
        self.n_heads = n_heads
        self.n_kernels = n_kernels
        self.dropout = dropout
        self.channel_mixing = channel_mixing
        self.channel_independence = channel_independence
        self.downsampling_layers = downsampling_layers
        self.downsampling_window = downsampling_window
        self.apply_nonstationary_norm = resolve_use_norm(use_norm, apply_nonstationary_norm)
        self.use_norm = self.apply_nonstationary_norm  # the former name

        # set up the model
        self.model = _TimeMixerPP(
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_pred_steps=self.n_pred_steps,
            n_pred_features=self.n_pred_features,
            term=self.term,
            n_layers=self.n_layers,
            d_model=self.d_model,
            d_ffn=self.d_ffn,
            n_heads=self.n_heads,
            dropout=self.dropout,
            top_k=self.top_k,
            n_kernels=self.n_kernels,
            channel_mixing=self.channel_mixing,
            channel_independence=self.channel_independence,
            downsampling_layers=self.downsampling_layers,
            downsampling_window=self.downsampling_window,
            use_norm=self.apply_nonstationary_norm,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
        )
        self._print_model_size()
        self._send_model_to_given_device()

        # set up the optimizer
        if isinstance(optimizer, Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = optimizer()  # instantiate the optimizer if it is a class
            assert isinstance(self.optimizer, Optimizer)
        self.optimizer.init_optimizer(self.model.parameters())

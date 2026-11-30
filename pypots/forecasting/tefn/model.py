"""
The implementation of TEFN for the partially-observed time-series forecasting task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from ...nn.modules.loss import MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNForecaster
from .core import _TEFN


class TEFN(BaseNNForecaster):
    """The PyTorch implementation of the TEFN forecasting model :cite:`zhan2025tefn`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_pred_steps :
        The number of steps in the forecasting time series.

    n_pred_features :
        The number of forecast target features. TEFN forecasts every input channel, as in its original design,
        and returns the first ``n_pred_features`` of them, so the target features must be the first columns of
        ``X``. Its missing-value embedding works along time within each channel, so the other input channels do
        not affect the target forecasts.

    n_fod :
        The number of FOD (frame of discernment) in the TEFN model.

    apply_nonstationary_norm :
        Whether to apply the non-stationary normalization to the input data.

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

    Capabilities
    ------------
    input_shape : supported, source_inspected
        X is [samples, steps, features]; fixed trained feature meaning/order and supported sequence length must
        match.

        Evidence: ``api=forecasting/tefn/model.py::TEFN``, ``dataset=data/dataset/base.py::BaseDataset``

    nan_input : supported, source_inspected
        BaseDataset supplies zero-filled values and masks. SaitsEmbedding consumes the value/mask concatenation;
        optional nonstationary normalization also uses the mask. X_pred and its observed mask supply
        training/validation targets.

        Evidence: ``api=forecasting/tefn/model.py::TEFN``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/tefn/core.py::_TEFN``,
        ``backbone=nn/modules/tefn/backbone.py::BackboneTEFN``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``

    physical_time_input : unsupported, source_inspected
        Ordered record positions; neither fit/predict nor the inspected data path consumes actual timestamps or
        physical deltas.

        Evidence: ``api=forecasting/tefn/model.py::TEFN``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/tefn/core.py::_TEFN``,
        ``backbone=nn/modules/tefn/backbone.py::BackboneTEFN``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``

    time_delta : unsupported, source_inspected
        No public input for user-supplied physical deltas; positions are not elapsed time.

        Evidence: ``api=forecasting/tefn/model.py::TEFN``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/tefn/core.py::_TEFN``,
        ``backbone=nn/modules/tefn/backbone.py::BackboneTEFN``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``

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

    channel_mixing : unsupported, source_inspected
        The embedding acts on each channel's time axis; both evidence kernels retain the channel index and sum only
        over FOD.

        Evidence: ``core=forecasting/tefn/core.py::_TEFN``, ``backbone=nn/modules/tefn/backbone.py::BackboneTEFN``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``kernel=nn/modules/tefn/layers.py::EvidenceMachineKernel``,
        ``normalization=nn/functional/normalization.py::nonstationary_norm``,
        ``denormalization=nn/functional/normalization.py::nonstationary_denorm``

    covariate_use : unsupported, source_inspected
        Forecasts retain the leading target channels; other historical channels cannot influence them at inference
        with fixed weights.

        Evidence: ``core=forecasting/tefn/core.py::_TEFN``, ``backbone=nn/modules/tefn/backbone.py::BackboneTEFN``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``kernel=nn/modules/tefn/layers.py::EvidenceMachineKernel``,
        ``normalization=nn/functional/normalization.py::nonstationary_norm``,
        ``denormalization=nn/functional/normalization.py::nonstationary_denorm``

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_pred_steps: int,
        n_pred_features: int,
        n_fod: int = 2,
        apply_nonstationary_norm: bool = False,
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
        self.n_fod = n_fod
        self.apply_nonstationary_norm = apply_nonstationary_norm

        # set up the model
        self.model = _TEFN(
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_pred_steps=self.n_pred_steps,
            n_pred_features=self.n_pred_features,
            n_fod=self.n_fod,
            apply_nonstationary_norm=self.apply_nonstationary_norm,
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

"""
The implementation of MixLinear for the partially-observed time-series forecasting task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from ...nn.modules.loss import MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNForecaster
from .core import _MixLinear


class MixLinear(BaseNNForecaster):
    """The PyTorch implementation of the MixLinear forecasting model :cite:`ma2026mixlinear`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_pred_steps :
        The number of steps in the forecasting time series.

    n_pred_features :
        The number of forecast target features. MixLinear forecasts every input channel, as in its original
        design, and returns the first ``n_pred_features`` of them, so the target features must be the first
        columns of ``X``. To read missing values, PyPOTS embeds the values and missing masks of all channels
        together before the MixLinear backbone, so the other input channels can affect the target forecasts.

    period_len :
        The segment length for the segment-based time-domain processing.
        Determines the local temporal granularity. Should satisfy ``period_len <= n_steps``.

    lpf :
        The number of low-frequency spectral components to retain in the
        frequency-domain pathway (low-pass filter cutoff).
        Must satisfy ``lpf <= ceil(n_steps / period_len)``.

    alpha :
        The mixing weight between the time-domain and frequency-domain pathway outputs.
        Final prediction = ``alpha * time_output + (1 - alpha) * freq_output + mean``.
        Should be in [0, 1].

    rank :
        The rank of the low-rank spectral filter used in the frequency pathway.
        Defaults to 2 as suggested in the original paper.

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
        X is [samples, steps, features]; the model uses configured dimensions and X_pred supplies forecast targets
        during fit.

        Evidence: ``api=forecasting/mixlinear/model.py::MixLinear``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/mixlinear/core.py::_MixLinear``

    nan_input : supported, source_inspected
        BaseDataset zero-fills NaNs; the SAITS embedding consumes observed masks and values before
        temporal/frequency processing.

        Evidence: ``api=forecasting/mixlinear/model.py::MixLinear``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/mixlinear/core.py::_MixLinear``,
        ``backbone=nn/modules/mixlinear/backbone.py::BackboneMixLinear``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``

    physical_time_input : unsupported, source_inspected
        The public fit/predict path assembles values and masks, not user timestamps; the horizon uses record
        positions.

        Evidence: ``api=forecasting/mixlinear/model.py::MixLinear``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/mixlinear/core.py::_MixLinear``,
        ``backbone=nn/modules/mixlinear/backbone.py::BackboneMixLinear``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``

    time_delta : unsupported, source_inspected
        No user-supplied physical elapsed-time input is assembled for this model.

        Evidence: ``api=forecasting/mixlinear/model.py::MixLinear``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/mixlinear/core.py::_MixLinear``,
        ``backbone=nn/modules/mixlinear/backbone.py::BackboneMixLinear``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``

    all_empty_window : unknown, documented
        No numerical verification of entirely unobserved histories.

        Evidence: none

    variable_length_padding : unknown, documented
        The public model configures a history length; missingness masks do not establish ragged-length support.

        Evidence: none

    quality_on_irregular_data : unknown, documented
        No irregular-sampling quality evaluation was performed.

        Evidence: none

    channel_mixing : supported, source_inspected
        The dense SAITS embedding mixes features before the backbone's per-channel time and frequency maps.

        Evidence: ``api=forecasting/mixlinear/model.py::MixLinear``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/mixlinear/core.py::_MixLinear``,
        ``backbone=nn/modules/mixlinear/backbone.py::BackboneMixLinear``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``

    covariate_use : supported, source_inspected
        Historical non-target channels can influence the leading targets through the embedding; no separate future
        covariate input.

        Evidence: ``api=forecasting/mixlinear/model.py::MixLinear``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/mixlinear/core.py::_MixLinear``,
        ``backbone=nn/modules/mixlinear/backbone.py::BackboneMixLinear``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_pred_steps: int,
        n_pred_features: int,
        period_len: int = 24,
        lpf: int = 2,
        alpha: float = 0.5,
        rank: int = 2,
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
        self.period_len = period_len
        self.lpf = lpf
        self.alpha = alpha
        self.rank = rank

        # set up the model
        self.model = _MixLinear(
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_pred_steps=self.n_pred_steps,
            n_pred_features=self.n_pred_features,
            period_len=self.period_len,
            lpf=self.lpf,
            alpha=self.alpha,
            rank=self.rank,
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

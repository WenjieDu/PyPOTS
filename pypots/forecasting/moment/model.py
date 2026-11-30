"""
The implementation of MOMENT for the partially-observed time-series forecasting task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from ...nn.modules.loss import MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNForecaster
from .core import _MOMENT


class MOMENT(BaseNNForecaster):
    """The PyTorch implementation of the MOMENT forecasting model :cite:`goswami2024moment`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_pred_steps :
        The number of steps in the forecasting time series.

    n_pred_features :
        The number of forecast features. Put the forecast targets first in the input columns when using
        the MOMENT time-series checkpoint.

    term :
        The forecasting term. Use 'long' with the time-series checkpoint to train its forecast head.
        The legacy path also accepts 'short'.

    patch_size :
        The patch length for patch embedding.

    patch_stride :
        The stride for patch embedding.

    transformer_backbone :
        "AutonLab/MOMENT-1-small", "AutonLab/MOMENT-1-base" or "AutonLab/MOMENT-1-large" loads that pretrained
        MOMENT checkpoint, as the official ``MOMENTPipeline`` does. Its 512-step context, 8-step patches and encoder
        dimensions then replace the architecture arguments, and every channel is processed independently. A T5
        or FLAN-T5 identifier keeps the legacy architecture: a T5 encoder with newly initialized time-series
        layers, built from the supplied architecture arguments.

    transformer_type :
        The type of the transformer model. It has to be one of ["encoder_only","decoder_only","encoder_decoder"].

    n_layers :
        The number of layers in the transformer backbone.

    d_ffn :
        The hidden size of the feed-forward network.

    d_model :
        The hidden size of the model backbone.

    d_ffn :
        The hidden size of the feed-forward network .

    dropout :
        The dropout rate for the model.

    head_dropout :
        The dropout rate for the head of the model.

    finetuning_mode :
        Use "linear-probing" or "end-to-end" with the time-series checkpoint. The legacy path also accepts "zero-shot".

    revin_affine :
        Whether to use affine transformation in the RevIn module.

    add_positional_embedding :
        Whether to add positional embedding in the model.

    value_embedding_bias :
        Whether to add bias in the value embedding.

    orth_gain :
        The gain for the orthogonal initialization.

    mask_ratio :
        The ratio of the mask for the model.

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

        Evidence: ``api=forecasting/moment/model.py::MOMENT``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/moment/core.py::_MOMENT``

    nan_input : supported, source_inspected
        Checkpoint path uses per-channel masks and NaN-aware normalization; legacy path embeds all values and masks
        through SAITS.

        Evidence: ``api=forecasting/moment/model.py::MOMENT``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/moment/core.py::_MOMENT``,
        ``backbone=nn/modules/moment/backbone.py::BackboneMOMENT``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``checkpoint=nn/modules/moment/checkpoint.py::CheckpointMOMENT``

    physical_time_input : unsupported, source_inspected
        The public fit/predict path assembles values and masks, not user timestamps; the horizon uses record
        positions.

        Evidence: ``api=forecasting/moment/model.py::MOMENT``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/moment/core.py::_MOMENT``,
        ``backbone=nn/modules/moment/backbone.py::BackboneMOMENT``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``checkpoint=nn/modules/moment/checkpoint.py::CheckpointMOMENT``

    time_delta : unsupported, source_inspected
        No user-supplied physical elapsed-time input is assembled for this model.

        Evidence: ``api=forecasting/moment/model.py::MOMENT``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/moment/core.py::_MOMENT``,
        ``backbone=nn/modules/moment/backbone.py::BackboneMOMENT``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``checkpoint=nn/modules/moment/checkpoint.py::CheckpointMOMENT``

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
        Legacy T5 path mixes features in SAITS; the MOMENT checkpoint path folds selected target channels into
        independent rows.

        Evidence: ``api=forecasting/moment/model.py::MOMENT``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/moment/core.py::_MOMENT``,
        ``backbone=nn/modules/moment/backbone.py::BackboneMOMENT``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``checkpoint=nn/modules/moment/checkpoint.py::CheckpointMOMENT``

    covariate_use : supported, source_inspected
        Legacy path can use non-target historical channels; checkpoint path slices the leading targets before
        inference and ignores other channels.

        Evidence: ``api=forecasting/moment/model.py::MOMENT``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/moment/core.py::_MOMENT``,
        ``backbone=nn/modules/moment/backbone.py::BackboneMOMENT``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``checkpoint=nn/modules/moment/checkpoint.py::CheckpointMOMENT``

    Profile details
    ---------------
    inputs.targets
        "X_pred [samples, n_pred_steps, n_pred_features]; checkpoint path requires leading targets, legacy path
        selects leading forecast representation channels."

    inputs.sequence_length
        "Legacy path uses configured n_steps; MOMENT checkpoint accepts history length from 1 to its checkpoint
        context length."

    limitations.omit
        [3]

    limitations.add
        ["MOMENT checkpoint requires cached weights; the legacy path uses a T5 encoder with initialized time-series
        layers.", "Checkpoint inference left-pads short histories; this does not establish general ragged-batch
        support."]

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_pred_steps: int,
        n_pred_features: int,
        term: str,
        patch_size: int,
        patch_stride: int,
        transformer_backbone: str,
        transformer_type: str,
        n_layers: int,
        d_ffn: int,
        d_model: int,
        dropout: float,
        head_dropout: float,
        finetuning_mode: str,
        revin_affine: bool,
        add_positional_embedding: bool,
        value_embedding_bias: bool,
        orth_gain: float,
        mask_ratio: float = 0.3,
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
            enable_amp=True,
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
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.dropout = dropout
        self.transformer_backbone = transformer_backbone
        self.transformer_type = transformer_type
        self.head_dropout = head_dropout
        self.finetuning_mode = finetuning_mode
        self.revin_affine = revin_affine
        self.add_positional_embedding = add_positional_embedding
        self.value_embedding_bias = value_embedding_bias
        self.orth_gain = orth_gain
        self.mask_ratio = mask_ratio
        # set up the model
        self.model = _MOMENT(
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_pred_steps=self.n_pred_steps,
            n_pred_features=self.n_pred_features,
            term=self.term,
            transformer_backbone=self.transformer_backbone,
            transformer_type=self.transformer_type,
            patch_size=self.patch_size,
            patch_stride=self.patch_stride,
            d_model=self.d_model,
            d_ffn=self.d_ffn,
            dropout=self.dropout,
            head_dropout=self.head_dropout,
            finetuning_mode=self.finetuning_mode,
            revin_affine=self.revin_affine,
            add_positional_embedding=self.add_positional_embedding,
            value_embedding_bias=self.value_embedding_bias,
            orth_gain=self.orth_gain,
            mask_ratio=self.mask_ratio,
            device=self.device,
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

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

    From the original paper: MOMENT pretrains a family of Transformer encoders from scratch on a large collection of
    public time series. The model uses patch embeddings and masked reconstruction to learn general representations.
    Task-specific heads, linear probing, or zero-shot reconstruction support downstream analysis under limited
    supervision.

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
        The number of forecast features. Put the forecast targets first in the input columns.

    term :
        The forecasting term. Use 'long' with the time-series checkpoint to train its forecast head.
        The legacy path also accepts 'short'.

    patch_size :
        The patch length for patch embedding.
        Decision parameter: choose a divisor of the input length on the configurable path or use the checkpoint-defined
        width. Fix this setting before hyperparameter search.

    patch_stride :
        The stride for patch embedding.
        Decision parameter: choose a stride equal to patch_size on the configurable path or use the checkpoint-defined
        stride. Fix this setting before hyperparameter search.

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
        The patch embedding and encoder width in the legacy MOMENT path.

    d_ffn :
        The hidden size of the feed-forward network .

    dropout :
        The dropout rate for the model.

    head_dropout :
        The dropout rate for the head of the model.
        Suggested tuning range: 0.0 to 0.3 (linear).

    finetuning_mode :
        Use "linear-probing" or "end-to-end" with the time-series checkpoint. The legacy path also accepts "zero-shot".
        Decision parameter: choose linear-probing to adapt the head only or end-to-end when the encoder needs updating.
        Fix this setting before hyperparameter search.

    revin_affine :
        Whether to use affine transformation in the RevIn module.
        Decision parameter: choose True when the configurable backbone needs learned scale and bias in its
        normalization. If the need for affine adjustment is uncertain, compare fixed alternatives before searching.

    add_positional_embedding :
        Whether to add positional embedding in the model.
        Decision parameter: choose True when the configurable backbone should encode absolute patch positions. Fix this
        setting before hyperparameter search.

    value_embedding_bias :
        Whether to add bias in the value embedding.
        Decision parameter: choose True when the configurable backbone should use an affine patch value projection. Fix
        this setting before hyperparameter search.

    orth_gain :
        The gain for the orthogonal initialization.
        Suggested tuning range: 0.5 to 2 (log). Applies to the configurable backbone.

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
    training : pretrained_finetune
        Uses a pretrained MOMENT checkpoint or legacy T5 encoder; fit trains task layers and may update encoder
        weights according to finetuning_mode.

    channel_mixing : unsupported
        Both paths patch each input channel separately through a shared encoder: the legacy T5 path uses
        :class:`~pypots.nn.modules.saits.ChannelwiseSaitsEmbedding`, and MOMENT checkpoints process channels
        independently.

    covariate_use : unsupported
        Other historical channels cannot affect the target forecasts on either path.

    input_missingness : configurable
        Legacy encoding pairs values and masks per channel; the checkpoint path slices away non-targets.

    target_subset : supported
        Checkpoint path selects the leading n_pred_features input channels. Legacy path selects leading forecast
        representation channels.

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

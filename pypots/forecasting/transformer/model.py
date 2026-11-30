"""
The implementation of Transformer for the partially-observed time-series forecasting task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from ...nn.modules.loss import MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNForecaster
from .core import _Transformer


class Transformer(BaseNNForecaster):
    """The PyTorch implementation of the Transformer model :cite:`vaswani2017Transformer`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_pred_steps :
        The number of steps in the forecasting time series.

    n_pred_features :
        The number of forecast target features. The decoder output is projected to ``n_pred_features`` outputs
        (``c_out`` in the original), so the other input channels can affect the target forecasts.

    n_encoder_layers :
        The number of layers in the Transformer encoder.

    n_decoder_layers :
        The number of layers in the Transformer decoder.

    d_model :
        The dimension of the model's backbone.
        It is the input dimension of the multi-head self-attention layers.

    n_heads :
        The number of heads in the multi-head self-attention mechanism.
        ``d_model`` must be divisible by ``n_heads``, and the result should be equal to ``d_k``.

    d_k :
        The dimension of the `keys` (K) and the `queries` (Q) in the DMSA mechanism.
        ``d_k`` should be the result of ``d_model`` divided by ``n_heads``. Although ``d_k`` can be directly calculated
        with given ``d_model`` and ``n_heads``, we want it be explicitly given together with ``d_v`` by users to ensure
        users be aware of them and to avoid any potential mistakes.

    d_v :
        The dimension of the `values` (V) in the DMSA mechanism.

    d_ffn :
        The dimension of the layer in the Feed-Forward Networks (FFN).

    dropout :
        The dropout rate for all fully-connected layers in the model.

    attn_dropout :
        The dropout rate for the attention mechanism.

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

        Evidence: ``api=forecasting/transformer/model.py::Transformer``,
        ``base=forecasting/base.py::BaseNNForecaster``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=forecasting/transformer/core.py::_Transformer``

    nan_input : supported, source_inspected
        BaseDataset zero-fills NaNs; encoder SAITS embeds values and masks; decoder sees fixed zero placeholders,
        not target values.

        Evidence: ``api=forecasting/transformer/model.py::Transformer``,
        ``base=forecasting/base.py::BaseNNForecaster``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=forecasting/transformer/core.py::_Transformer``,
        ``embedding_backbone=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``encoder=nn/modules/transformer/autoencoder.py::TransformerEncoder``,
        ``decoder=nn/modules/transformer/autoencoder.py::TransformerDecoder``

    physical_time_input : unsupported, source_inspected
        The public fit/predict path assembles values and masks, not user timestamps; the horizon uses record
        positions.

        Evidence: ``api=forecasting/transformer/model.py::Transformer``,
        ``base=forecasting/base.py::BaseNNForecaster``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=forecasting/transformer/core.py::_Transformer``,
        ``embedding_backbone=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``encoder=nn/modules/transformer/autoencoder.py::TransformerEncoder``,
        ``decoder=nn/modules/transformer/autoencoder.py::TransformerDecoder``

    time_delta : unsupported, source_inspected
        No user-supplied physical elapsed-time input is assembled for this model.

        Evidence: ``api=forecasting/transformer/model.py::Transformer``,
        ``base=forecasting/base.py::BaseNNForecaster``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=forecasting/transformer/core.py::_Transformer``,
        ``embedding_backbone=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``encoder=nn/modules/transformer/autoencoder.py::TransformerEncoder``,
        ``decoder=nn/modules/transformer/autoencoder.py::TransformerDecoder``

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
        The encoder's dense SAITS embedding combines all feature values/masks; decoder attends to that
        representation.

        Evidence: ``api=forecasting/transformer/model.py::Transformer``,
        ``base=forecasting/base.py::BaseNNForecaster``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=forecasting/transformer/core.py::_Transformer``,
        ``embedding_backbone=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``encoder=nn/modules/transformer/autoencoder.py::TransformerEncoder``,
        ``decoder=nn/modules/transformer/autoencoder.py::TransformerDecoder``

    covariate_use : supported, source_inspected
        Historical non-target channels may affect the projected outputs; the decoder does not accept future
        covariates.

        Evidence: ``api=forecasting/transformer/model.py::Transformer``,
        ``base=forecasting/base.py::BaseNNForecaster``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=forecasting/transformer/core.py::_Transformer``,
        ``embedding_backbone=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``encoder=nn/modules/transformer/autoencoder.py::TransformerEncoder``,
        ``decoder=nn/modules/transformer/autoencoder.py::TransformerDecoder``

    Profile details
    ---------------
    inputs.targets
        "X_pred [samples, n_pred_steps, n_pred_features] for fit/validation; output channels follow supervised
        target order."

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_pred_steps: int,
        n_pred_features: int,
        n_encoder_layers: int,
        n_decoder_layers: int,
        d_model: int,
        n_heads: int,
        d_k: int,
        d_v: int,
        d_ffn: int,
        dropout: float = 0,
        attn_dropout: float = 0,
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
        self.n_encoder_layers = n_encoder_layers
        self.n_decoder_layers = n_decoder_layers
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.dropout = dropout
        self.attn_dropout = attn_dropout

        # set up the model
        self.model = _Transformer(
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_pred_steps=self.n_pred_steps,
            n_pred_features=self.n_pred_features,
            n_encoder_layers=self.n_encoder_layers,
            n_decoder_layers=self.n_decoder_layers,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            d_ffn=self.d_ffn,
            dropout=self.dropout,
            attn_dropout=self.attn_dropout,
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

"""
The implementation of iTransformer for the partially-observed time-series anomaly detection task.
"""

# Created by Yiyuan Yang <yyy1997sjz@gmail.com>
# License: BSD-3-Clause

import torch
from torch.utils.data import DataLoader

from ...data.checking import key_in_data_set
from ...imputation.itransformer.core import _iTransformer
from ...imputation.saits.data import DatasetForSAITS
from ...nn.modules.loss import MAE, MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ...utils.logging import logger
from ..base import BaseNNDetector


class iTransformer(BaseNNDetector):
    """The PyTorch implementation of the iTransformer model :cite:`liu2024itransformer` for the anomaly detection task.

    Parameters
    ----------
    n_steps : int
        The number of time steps in the time-series data sample.

    n_features : int
        The number of features in the time-series data sample.

    anomaly_rate : float
        The estimated anomaly rate in the dataset, within the range (0, 1). Used for thresholding.

    n_layers : int
        The number of layers in the iTransformer model.

    d_model : int
        The dimensionality of the model input and output features.

    n_heads : int
        The number of heads in the multi-head self-attention mechanism.

    d_k : int
        The dimensionality of keys and queries in the self-attention mechanism.

    d_v : int
        The dimensionality of values in the self-attention mechanism.

    d_ffn : int
        The dimensionality of the feed-forward network within each block.

    dropout : float, optional
        Dropout rate applied to all fully-connected layers. Default is 0.

    attn_dropout : float, optional
        Dropout rate used in the attention layers. Default is 0.

    batch_size : int, optional
        Number of samples per batch during training and evaluation.

    epochs : int, optional
        Total number of training epochs.

    patience : int, optional
        Number of epochs to wait for improvement before triggering early stopping. Disabled if None.

    training_time_limit : int, optional
        The wall-clock training limit in seconds, checked at the end of every epoch. Once reached, training stops
        and the best model so far is kept, like early stopping. Leaving it default as None disables the limit.

    training_loss : Criterion or type, optional
        Loss function used during training. Defaults to MAE.

    validation_metric : Criterion or type, optional
        Metric used during validation. Defaults to MSE.

    optimizer : Optimizer or type, optional
        Optimizer used for training. Defaults to custom Adam optimizer.

    num_workers : int, optional
        Number of subprocesses used for data loading.

    device : str, torch.device, or list, optional
        Device(s) used for model training and inference. Supports multi-GPU training.

    saving_path : str, optional
        Path to save model checkpoints and training logs. No saving if None.

    model_saving_strategy : str or None, optional
        Strategy to save models: one of {None, "best", "better", "all"}.

    verbose : bool, optional
        Whether to print training logs during execution.

    ORT_weight : float, optional
        The weight for the ORT loss.

    MIT_weight : float, optional
        The weight for the MIT loss.

    Capabilities
    ------------
    input_shape : supported, source_inspected
        X is [samples, steps, features]; fixed trained feature meaning/order and supported sequence length must
        match.

        Evidence: ``api=anomaly_detection/itransformer/model.py::iTransformer``,
        ``dataset=data/dataset/base.py::BaseDataset``

    nan_input : supported, source_inspected
        DatasetForSAITS supplies zero-filled values, observed and artificial indicating masks. The reused imputation
        core concatenates values and masks before SaitsEmbedding, then reconstructs features; observed positions
        drive scoring.

        Evidence: ``api=anomaly_detection/itransformer/model.py::iTransformer``,
        ``base=anomaly_detection/base.py::BaseNNDetector``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=imputation/saits/data.py::DatasetForSAITS``,
        ``core=imputation/itransformer/core.py::_iTransformer``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``backbone=nn/modules/transformer/autoencoder.py::TransformerEncoder``

    physical_time_input : unsupported, source_inspected
        Ordered record positions; neither fit/predict nor the inspected data path consumes actual timestamps or
        physical deltas.

        Evidence: ``api=anomaly_detection/itransformer/model.py::iTransformer``,
        ``base=anomaly_detection/base.py::BaseNNDetector``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=imputation/saits/data.py::DatasetForSAITS``,
        ``core=imputation/itransformer/core.py::_iTransformer``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``backbone=nn/modules/transformer/autoencoder.py::TransformerEncoder``

    time_delta : unsupported, source_inspected
        No public input for user-supplied physical deltas; positions are not elapsed time.

        Evidence: ``api=anomaly_detection/itransformer/model.py::iTransformer``,
        ``base=anomaly_detection/base.py::BaseNNDetector``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=imputation/saits/data.py::DatasetForSAITS``,
        ``core=imputation/itransformer/core.py::_iTransformer``,
        ``embedding=nn/modules/saits/embedding.py::SaitsEmbedding``,
        ``backbone=nn/modules/transformer/autoencoder.py::TransformerEncoder``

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
    limitations.add
        ["Default predict uses historical train-plus-test percentile calibration. return_scores=True does not
        calibrate; a saved threshold gives fixed decisions. No SKAB recall/quality claim is made."]

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        anomaly_rate: float,
        n_layers: int,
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
        training_loss: Criterion | type = MAE,
        validation_metric: Criterion | type = MSE,
        optimizer: Optimizer | type = Adam,
        num_workers: int = 0,
        device: str | torch.device | list | None = None,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
        ORT_weight: float = 1,
        MIT_weight: float = 1,
    ):
        super().__init__(
            anomaly_rate=anomaly_rate,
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

        if d_model != n_heads * d_k:
            logger.warning(
                f"‼️ d_model must = n_heads * d_k, got d_model={d_model}, n_heads={n_heads}, d_k={d_k}. Resetting..."
            )
            d_model = n_heads * d_k
            logger.warning(f"⚠️ d_model is reset to {d_model}")

        self.n_steps = n_steps
        self.n_features = n_features
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.d_ffn = d_ffn
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight

        self.model = _iTransformer(
            n_layers=self.n_layers,
            n_steps=self.n_steps,
            n_features=self.n_features,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            d_ffn=self.d_ffn,
            dropout=self.dropout,
            attn_dropout=self.attn_dropout,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
            ORT_weight=self.ORT_weight,
            MIT_weight=self.MIT_weight,
        )

        self._send_model_to_given_device()
        self._print_model_size()

        if isinstance(optimizer, Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = optimizer()
            assert isinstance(self.optimizer, Optimizer)
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        """
        Prepares input batch for training.

        Returns
        -------
        dict
            Dictionary containing 'X', 'missing_mask', 'X_ori', and 'indicating_mask'.
        """
        _indices, X, missing_mask, X_ori, indicating_mask = self._send_data_to_given_device(data)
        return {
            "X": X,
            "missing_mask": missing_mask,
            "X_ori": X_ori,
            "indicating_mask": indicating_mask,
        }

    def _assemble_input_for_validating(self, data: list) -> dict:
        """
        Prepares input batch for validation.

        Returns
        -------
        dict
            Same structure as training input.
        """
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        """
        Prepares input batch for inference (testing).

        Returns
        -------
        dict
            Dictionary containing 'X' and 'missing_mask' only.
        """
        _indices, X, missing_mask = self._send_data_to_given_device(data)
        return {
            "X": X,
            "missing_mask": missing_mask,
        }

    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        """
        Trains the model on the given dataset.

        Parameters
        ----------
        train_set : dict or str
            Training dataset or its file path.

        val_set : dict or str, optional
            Validation dataset. Must contain 'X_ori'.

        file_type : str, optional
            File type if data is loaded from disk. Default is "hdf5".
        """
        self.train_set = train_set

        train_dataset = DatasetForSAITS(train_set, return_X_ori=False, return_y=False, file_type=file_type)
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

        val_dataloader = None
        if val_set is not None:
            if not key_in_data_set("X_ori", val_set):
                raise ValueError("val_set must contain 'X_ori' for model validation.")
            val_dataset = DatasetForSAITS(val_set, return_X_ori=True, return_y=False, file_type=file_type)
            val_dataloader = DataLoader(
                val_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )

        self._train_model(train_dataloader, val_dataloader)
        self.model.load_state_dict(self.best_model_dict)
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

"""
The implementation of TSLANet for the partially-observed time-series imputation task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch.utils.data import DataLoader

from ...data.checking import key_in_data_set
from ...nn.modules.loss import MAE, MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNImputer
from ..saits.data import DatasetForSAITS
from .core import _TSLANet


class TSLANet(BaseNNImputer):
    """The PyTorch implementation of the TSLANet model :cite:`eldele2024tslanet`.

    From the original paper: TSLANet uses lightweight spectral and convolutional blocks to learn time series
    representations. Its adaptive spectral block filters frequency components and its interactive convolution block
    learns local interactions. The representations are used for classification, forecasting and anomaly detection.

    As in the paper, training has two stages: the network first learns to reconstruct randomly masked patches, and is
    then trained on the task itself, here with the loss of SAITS.

    See :ref:`hyperparameter-tuning` for common settings.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_layers :
        The number of layers in the TSLANet model.

    patch_size :
        The patch size in the TSLANet model.
        Decision parameter: choose a patch width of at least 2 that preserves the intended time scale and leaves at
        least two training patches. If the time scale is unclear, compare a few candidates on validation data.

    d_embedding :
        The embedding dimension of the TSLANet model.
        Suggested tuning range: 16 to 128 (log).

    mask_ratio :
        The random masking ratio of the data input to TSLANet model.
        Suggested tuning range: 0.15 to 0.5 (linear). Ensure the patch count leaves visible and masked patches.

    dropout :
        The dropout rate for the model.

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

    ORT_weight :
        The weight for the ORT loss, the same as SAITS.

    MIT_weight :
        The weight for the MIT loss, the same as SAITS.

    apply_nonstationary_norm :
        Whether to remove the mean and standard deviation of each input window before the network and to restore
        them in its output. See :ref:`window-normalization`, and use one value for all models of a comparison.
        Decision parameter: choose True when the windows have different levels or scales, and False when a level or
        scale tells the model something it needs. If uncertain, compare both on validation data before searching
        other settings.
        The paper normalizes the window for forecasting (§4.2). Set it to True to follow the authors.

    pretrain_epochs :
        The number of epochs for pretraining the model on masked patches, before the training epochs.
        Suggested tuning range: 2 to 20 (linear).
    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_layers: int,
        patch_size: int,
        d_embedding: int,
        mask_ratio: float = 0.4,
        dropout: float = 0.15,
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
        apply_nonstationary_norm: bool = False,
        pretrain_epochs: int = 10,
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

        if pretrain_epochs and not 0 < mask_ratio <= 1:
            raise ValueError(
                "The pretraining needs a mask_ratio above 0 and at most 1. Set pretrain_epochs=0 to skip it."
            )

        self.n_steps = n_steps
        self.n_features = n_features

        # model hyperparameters
        self.n_layers = n_layers
        self.patch_size = patch_size
        self.d_embedding = d_embedding
        self.dropout = dropout
        self.mask_ratio = mask_ratio
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight
        self.pretrain_epochs = pretrain_epochs
        self.apply_nonstationary_norm = apply_nonstationary_norm

        # set up the model
        self.model = _TSLANet(
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_layers=self.n_layers,
            patch_size=self.patch_size,
            d_embedding=self.d_embedding,
            dropout=self.dropout,
            mask_ratio=self.mask_ratio,
            ORT_weight=self.ORT_weight,
            MIT_weight=self.MIT_weight,
            apply_nonstationary_norm=self.apply_nonstationary_norm,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
        )
        self._send_model_to_given_device()
        self._print_model_size()

        # set up the optimizer
        if isinstance(optimizer, Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = optimizer()  # instantiate the optimizer if it is a class
            assert isinstance(self.optimizer, Optimizer)
        self.optimizer.init_optimizer(self.model.parameters())

    def _assemble_input_for_training(self, data: list) -> dict:
        (
            _indices,
            X,
            missing_mask,
            X_ori,
            indicating_mask,
        ) = self._send_data_to_given_device(data)

        inputs = {
            "X": X,
            "missing_mask": missing_mask,
            "X_ori": X_ori,
            "indicating_mask": indicating_mask,
        }

        return inputs

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        _indices, X, missing_mask = self._send_data_to_given_device(data)

        inputs = {
            "X": X,
            "missing_mask": missing_mask,
        }

        return inputs

    def _pretrain(self, train_dataloader: DataLoader, record) -> None:
        record.phase("pretraining")
        self.model.train()
        for _ in range(self.pretrain_epochs):
            if self._stop_before_backtest_epoch(record):
                break  # the training loop meets the same limit and reports it
            for data in train_dataloader:
                self.optimizer.zero_grad()
                results = self.model(self._assemble_input_for_training(data), pretrain=True)
                results["loss"].sum().backward()
                self.optimizer.step()
                record.step(results)
            self.optimizer.finish_epoch()
        record.phase("training")

    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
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

        # Step 2: train the model and freeze it
        self._train_model(train_dataloader, val_dataloader)
        self.model.load_state_dict(self.best_model_dict)

        # Step 3: save the model if necessary
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

"""
The implementation of ModernTCN for the partially-observed time-series imputation task.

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
from .core import _ModernTCN


class ModernTCN(BaseNNImputer):
    """The PyTorch implementation of the ModernTCN model.
    ModernTCN is originally proposed by Luo et al. in :cite:`luo2024moderntcn`.

    From the original paper: ModernTCN modernizes temporal convolutional networks for time series analysis. Large-
    kernel depthwise convolutions model temporal dependence. Separate grouped convolutional feed-forward components
    learn within-variable and cross-variable representations, which are used by task-specific heads.

    See :ref:`hyperparameter-tuning` for common settings.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    patch_size :
        The size of the patch for the patching mechanism.
        Decision parameter: choose a patch width for the target resolution that is at least the stride. If the time
        scale is unclear, compare a few candidates on validation data.

    patch_stride :
        The stride for the patching mechanism.
        Decision parameter: choose the patch spacing for the target resolution, at most both patch_size and n_steps. If
        the time scale is unclear, compare a few candidates on validation data.

    downsampling_ratio :
        The downsampling ratio for the downsampling mechanism.
        Must be int, because it is also used as kernel size and stride of convolution modules in ModernTCN.
        Decision parameter: choose a stage stride that produces the desired temporal resolution and leaves enough
        patches per stage. Fix this setting before hyperparameter search.

    ffn_ratio :
        The ratio for the feed-forward neural network in the model.
        Must be int.
        Suggested tuning range: 2 to 8 (linear).

    num_blocks :
        The number of blocks for the model. It should be a list of integers.
        Suggested tuning range: 1 to 3 per stage (linear). Supply one value per stage.

    large_size :
        The size of the large kernel. It should be a list of odd integers.
        Suggested tuning range: 7 to 31 per stage (linear). Use odd sizes at least as large as the paired small kernels.

    small_size :
        The size of the small kernel. It should be a list of odd integers.
        Suggested tuning range: 3 to 9 per stage (linear). Use odd sizes no larger than the corresponding large kernel.

    dims :
        The dimensions for the model. It should be a list of integers.
        Suggested tuning range: 16 to 128 per stage (log). Supply one positive width per stage.

    small_kernel_merged :
        Whether the small kernel is merged.
        Decision parameter: choose True when the model should start with the single merged kernel, such as for a fused
        checkpoint. Fix this setting before hyperparameter search.

    backbone_dropout :
        The dropout rate for the backbone of the model.
        Suggested tuning range: 0.0 to 0.3 (linear).

    head_dropout :
        The dropout rate for the head of the model.
        Suggested tuning range: 0.0 to 0.3 (linear).

    use_multi_scale :
        Whether to use multi-scale fusing.
        Decision parameter: choose False when later stages downsample the patches so the head width matches the final
        stage. Fix this setting before hyperparameter search.

    individual :
        Whether to make a linear layer for each variate/channel/feature individually.
        Decision parameter: choose True when features need separate weights and False when they can share the same
        transformation. If uncertain, compare fixed alternatives on validation data before searching other settings.

    apply_nonstationary_norm :
        Whether to remove the mean and standard deviation of each input window before the network and to restore
        them in its output. See :ref:`window-normalization`, and use one value for all models of a comparison.
        Decision parameter: choose True when the windows have different levels or scales, and False when a level or
        scale tells the model something it needs. If uncertain, compare both on validation data before searching
        other settings.
        The paper normalizes the window (Appendix B.2). Set it to True to follow the authors.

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
    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        patch_size: int,
        patch_stride: int,
        downsampling_ratio: int,
        ffn_ratio: int,
        num_blocks: list,
        large_size: list,
        small_size: list,
        dims: list,
        small_kernel_merged: bool = False,
        backbone_dropout: float = 0.1,
        head_dropout: float = 0.1,
        use_multi_scale: bool = True,
        individual: bool = False,
        apply_nonstationary_norm: bool = False,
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
        assert len(num_blocks) == len(dims) == len(large_size) == len(small_size), (
            "The length of num_blocks, dims, large_size, and small_size should be the same."
        )

        self.n_steps = n_steps
        self.n_features = n_features

        # set up the model
        self.model = _ModernTCN(
            n_steps=n_steps,
            n_features=n_features,
            patch_size=patch_size,
            patch_stride=patch_stride,
            downsampling_ratio=downsampling_ratio,
            ffn_ratio=ffn_ratio,
            num_blocks=num_blocks,
            large_size=large_size,
            small_size=small_size,
            dims=dims,
            small_kernel_merged=small_kernel_merged,
            backbone_dropout=backbone_dropout,
            head_dropout=head_dropout,
            use_multi_scale=use_multi_scale,
            individual=individual,
            apply_nonstationary_norm=apply_nonstationary_norm,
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

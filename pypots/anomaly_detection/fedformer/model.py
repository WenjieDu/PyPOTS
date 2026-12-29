"""
The implementation of FEDformer for the partially-observed time-series anomaly detection task.

"""

# Created by Yiyuan Yang <yyy1997sjz@gmail.com>
# License: BSD-3-Clause

import torch
from torch.utils.data import DataLoader

from ...data.checking import key_in_data_set
from ...imputation.fedformer.core import _FEDformer
from ...imputation.saits.data import DatasetForSAITS
from ...nn.functional import normalize_windows
from ...nn.modules.loss import MAE, MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNDetector


class FEDformer(BaseNNDetector):
    """The PyTorch implementation of the FEDformer model for the anomaly detection task.

    From the original paper: FEDformer combines series decomposition with frequency-enhanced Transformer blocks.
    Seasonal and trend components are separated inside the network. Fourier or wavelet representations replace dense
    temporal attention with a reduced set of spectral modes.

    FEDformer was originally proposed by Zhou et al. in :cite:`zhou2022fedformer`.

    See :ref:`hyperparameter-tuning` for common settings.

    Parameters
    ----------
    n_steps : int
        Number of time steps in the time-series data sample.

    n_features : int
        Number of features in the time-series data sample.

    anomaly_rate : float
        Estimated anomaly rate in the dataset, within (0, 1). Used for thresholding.

    n_layers : int
        Number of layers in the FEDformer.

    n_heads : int
        Number of heads in the multi-head attention mechanism.

    d_model : int
        Dimension of model input and output features.

    d_ffn : int
        Dimension of feed-forward network.

    moving_avg_window_size : int or sequence of int
        Pass a positive integer for a single moving average or a list or tuple of window sizes
        for FEDformer's learned mixture. The paper uses [7, 12, 14, 24, 48] (Appendix E.5).

    dropout : float, optional
        Dropout rate. Default is 0.

    version : str, optional
        FEDformer version: "Wavelets" or "Fourier". Default is "Fourier".
        Decision parameter: choose Fourier for a frequency-mode representation or Wavelets for a wavelet decomposition.
        Fix this setting before hyperparameter search.

    modes : int, optional
        Number of frequency modes. Default is 32.
        Suggested tuning range: 4 to 32 (linear). In Fourier mode, extra modes above n_steps // 2 are unused.

    mode_select : str, optional
        Mode selection strategy: "random" or "low". Default is "random".
        Decision parameter: choose low for a low-frequency prior or random when the Fourier block should sample from a
        broader band. Fix this setting before hyperparameter search.

    ORT_weight : float, optional
        Weight for ORT loss term.

    MIT_weight : float, optional
        Weight for MIT loss term.

    batch_size : int, optional
        Training batch size. Default is 32.

    epochs : int, optional
        Total training epochs. Default is 100.

    patience : int, optional
        Patience for early stopping. Disabled if None.

    training_time_limit : int, optional
        The wall-clock training limit in seconds, checked at the end of every epoch. Once reached, training stops
        and the best model so far is kept, like early stopping. Leaving it default as None disables the limit.

    training_loss : Criterion or type, optional
        Loss function during training. Default is MAE.

    validation_metric : Criterion or type, optional
        Metric function during validation. Default is MSE.

    optimizer : Optimizer or type, optional
        Optimizer. Default is custom Adam optimizer.

    num_workers : int, optional
        Number of subprocesses for data loading.

    device : str, torch.device, or list, optional
        Device(s) for training and inference.

    saving_path : str, optional
        Path to save model checkpoints and logs.

    model_saving_strategy : str or None, optional
        Checkpoint saving strategy: {None, "best", "better", "all"}.

    verbose : bool, optional
        Whether to print training logs.

    apply_nonstationary_norm : bool, optional
        Whether to remove the mean and standard deviation of each input window before the network and to restore
        them in its output. See :ref:`window-normalization`, and use one value for all models of a comparison.
        Decision parameter: choose False when an anomaly can shift the level or scale of a whole window, which
        this hides. If uncertain, compare both before searching other settings.
    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        anomaly_rate: float,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ffn: int,
        moving_avg_window_size: int | list[int] | tuple[int, ...],
        dropout: float = 0,
        version="Fourier",
        modes=32,
        mode_select="random",
        ORT_weight: float = 1,
        MIT_weight: float = 1,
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
        apply_nonstationary_norm: bool = False,
    ):
        # Initialize base detector with anomaly rate and basic configs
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

        # Store model architecture hyperparameters
        self.n_steps = n_steps
        self.n_features = n_features
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.moving_avg_window_size = moving_avg_window_size
        self.dropout = dropout
        self.version = version
        self.modes = modes
        self.mode_select = mode_select
        self.ORT_weight = ORT_weight
        self.MIT_weight = MIT_weight

        # Instantiate FEDformer model
        self.model = _FEDformer(
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_layers=self.n_layers,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ffn=self.d_ffn,
            moving_avg_window_size=self.moving_avg_window_size,
            dropout=self.dropout,
            version=self.version,
            modes=self.modes,
            mode_select=self.mode_select,
            ORT_weight=self.ORT_weight,
            MIT_weight=self.MIT_weight,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
        )
        self.apply_nonstationary_norm = apply_nonstationary_norm
        if apply_nonstationary_norm:
            normalize_windows(self.model)
        self._send_model_to_given_device()
        self._print_model_size()

        # Initialize optimizer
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
        Prepares input batch for testing (inference).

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
        self.train_set = train_set  # Store training set for possible future use

        # Step 1: Wrap training dataset
        train_dataset = DatasetForSAITS(train_set, return_X_ori=False, return_y=False, file_type=file_type)
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

        # Step 2: Wrap validation dataset if provided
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

        # Step 3: Train the model
        self._train_model(train_dataloader, val_dataloader)

        # Step 4: Restore the best model weights
        self.model.load_state_dict(self.best_model_dict)

        # Step 5: Save the model if saving is enabled
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

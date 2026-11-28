"""Train and restore a standard PyPOTS forecaster from a validated spec."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from copy import deepcopy

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from ..base import _TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY
from ..forecasting.base import BaseNNForecaster
from ..nn.blocks import build_block
from ..nn.modules import Criterion, ModelCore
from ..nn.modules.loss import MSE
from ..optim import Adam
from ..optim.base import Optimizer
from .spec import _compile, validate_spec


class _ComposedCore(ModelCore):
    def __init__(self, plan, input_names, training_loss, validation_metric):
        super().__init__()
        self.stages = nn.ModuleList(build_block(name, dims, **params) for name, dims, params in plan)
        self.input_names = input_names
        self.training_loss = training_loss
        self.validation_metric = training_loss if type(validation_metric) is Criterion else validation_metric

    def forward(self, inputs: dict, calc_criterion: bool = False) -> dict:
        forecasting = self.stages[0](*(inputs[key] for key in self.input_names))
        for index in range(1, len(self.stages)):
            forecasting = self.stages[index](forecasting)
        result = {"forecasting": forecasting}
        if calc_criterion:
            criterion = self.training_loss if self.training else self.validation_metric
            result["loss" if self.training else "metric"] = criterion(
                inputs["X_pred"], forecasting, inputs["X_pred_missing_mask"]
            )
        return result


class ComposedForecaster(BaseNNForecaster):
    """Forecast with a linear sequence of PyPOTS catalog blocks.

    Parameters
    ----------
    spec : dict
        Forecasting composition v1. Static validation runs before construction.
    batch_size : int
        Samples per training or inference batch.
    epochs : int
        Maximum training epochs.
    patience : int or None
        Early-stopping patience.
    training_loss, validation_metric : Criterion or type
        Mask-aware training and validation criteria.
    optimizer : Optimizer or type
        PyPOTS optimizer instance or class.
    num_workers : int
        Data-loading worker count.
    device : str, torch.device, list or None
        Device selection as in BaseNNForecaster.
    enable_amp : bool
        Enable automatic mixed precision on supported devices.
    saving_path : str or None
        Directory for training checkpoints and logs.
    model_saving_strategy : str or None
        Checkpoint policy as in BaseNNForecaster.
    verbose : bool
        Log training progress.
    """

    def __init__(
        self,
        spec: dict,
        batch_size: int = 32,
        epochs: int = 100,
        patience: int | None = None,
        training_loss: Criterion | type = MSE,
        validation_metric: Criterion | type = MSE,
        optimizer: Optimizer | type = Adam,
        num_workers: int = 0,
        device: str | torch.device | list | None = None,
        enable_amp: bool = False,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
    ):
        stages, plan = _compile(spec)
        super().__init__(
            training_loss=training_loss,
            validation_metric=validation_metric,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            num_workers=num_workers,
            device=device,
            enable_amp=enable_amp,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )
        self.spec = deepcopy(spec)
        dims = self.spec["dims"]
        self.n_steps, self.n_features, self.n_pred_steps, self.n_pred_features = (
            dims[key] for key in ("T", "F", "H", "K")
        )
        self.model = _ComposedCore(plan, stages[0]["input_names"], self.training_loss, self.validation_metric)
        self._print_model_size()
        self._send_model_to_given_device()
        self.optimizer = optimizer if isinstance(optimizer, Optimizer) else optimizer()
        self.optimizer.init_optimizer(self.model.parameters())

    def _check_data(self, data, name, file_type, *, targets):
        fields = {"X": (("n_steps", self.n_steps), ("n_features", self.n_features))}
        if targets:
            fields["X_pred"] = (("n_pred_steps", self.n_pred_steps), ("n_pred_features", self.n_pred_features))

        def check_shapes(dataset):
            samples = None
            for key, dimensions in fields.items():
                if key not in dataset:
                    raise ValueError(f"{name} must contain {key!r}")
                shape = np.shape(dataset[key])
                if len(shape) != 3:
                    raise ValueError(f"{name}.{key} must have rank 3, got {shape}")
                if samples is not None and shape[0] != samples:
                    raise ValueError(f"{name}.X and {name}.X_pred must have the same sample count")
                samples = shape[0]
                for (field, expected), actual in zip(dimensions, shape[1:], strict=True):
                    if actual != expected:
                        raise ValueError(f"{name}.{key} {field} must match spec ({expected}), got {actual}")

        if isinstance(data, str):
            if file_type != "hdf5":
                raise ValueError(f"{name} supports only hdf5 files, got {file_type!r}")
            with h5py.File(data, "r") as dataset:
                check_shapes(dataset)
        else:
            check_shapes(data)

    def fit(self, train_set: dict | str, val_set: dict | str | None = None, file_type: str = "hdf5") -> None:
        """Check history and target dimensions, then fit with the standard forecaster loop."""
        self._check_data(train_set, "train_set", file_type, targets=True)
        if val_set is not None:
            self._check_data(val_set, "val_set", file_type, targets=True)
        super().fit(train_set, val_set, file_type)

    def predict(self, test_set: dict | str, file_type: str = "hdf5", **kwargs) -> dict:
        """Check history dimensions and return the standard forecasting result."""
        self._check_data(test_set, "test_set", file_type, targets=False)
        return super().predict(test_set, file_type, **kwargs)

    def _restore(self, state):
        module = self.model
        if isinstance(module, (nn.DataParallel, DistributedDataParallel)):
            module = module.module
        module.load_state_dict(state)
        self.model.eval()

    def profile(self) -> dict:
        """Return the profile derived from this model's spec (see :func:`pypots.compose.derive_profile`)."""
        from .profile import derive_profile

        return derive_profile(self.spec)

    def load(self, path: str) -> None:
        """Load weights from a checkpoint with the same spec as this model."""
        spec, state = _read_checkpoint(path)
        validate_spec(spec)
        if spec != self.spec:
            raise ValueError("checkpoint spec does not match the requested spec")
        self._restore(state)


def _read_checkpoint(path):
    # The shared legacy loader can deserialize whole model objects. Composed checkpoints contain plain metadata.
    if not _TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY:
        raise RuntimeError("Loading composed checkpoints requires a PyTorch with weights_only support")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("hyperparameters") if isinstance(checkpoint, dict) else None
    if not isinstance(metadata, dict) or "spec" not in metadata:
        raise ValueError("checkpoint does not contain a composed forecaster spec")
    if "model_state_dict" not in checkpoint:
        raise ValueError("checkpoint does not contain a model_state_dict")
    state = checkpoint["model_state_dict"]
    if not isinstance(state, dict):
        raise TypeError("checkpoint model_state_dict must be a dictionary")
    return metadata["spec"], state


def load_composed(path, **runtime_args) -> ComposedForecaster:
    """Rebuild a composed forecaster from a checkpoint and restore it in eval mode.

    Parameters
    ----------
    path : str or os.PathLike
        A PyPOTS checkpoint saved by ComposedForecaster.
    **runtime_args : dict
        Runtime settings such as device and batch_size passed to the constructor.
    """
    spec, state = _read_checkpoint(path)
    model = ComposedForecaster(spec, **runtime_args)
    model._restore(state)
    return model

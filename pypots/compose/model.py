"""Train and restore standard PyPOTS forecasters and imputers from validated specs."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause
from copy import deepcopy
from typing import TYPE_CHECKING

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from pypots.utils.refusals import refusal

from ..data.checking import key_in_data_set
from ..data.saving.h5 import h5_read_refusal
from ..forecasting.base import BaseNNForecaster
from ..imputation.base import BaseNNImputer
from ..imputation.saits.data import DatasetForSAITS
from ..nn.blocks import build_block
from ..nn.modules import Criterion, ModelCore
from ..nn.modules.loss import MAE, MSE
from ..nn.modules.saits import SaitsLoss
from ..optim import Adam
from ..optim.base import Optimizer
from ..utils.artifact_registry import register_model_restorer
from .checkpoint import initialize_ts2vec, read_weights
from .spec import _compile, validate_spec

if TYPE_CHECKING:
    from .classification import ComposedClassifier


class _Graph(nn.Module):
    """Run catalog blocks in topological order, wiring each stage to its named inputs."""

    def __init__(self, plan, output):
        super().__init__()
        self.stages = nn.ModuleList(build_block(step["block"], step["scope"], **step["params"]) for step in plan)
        for stage, step in zip(self.stages, plan, strict=True):
            if "pretrained" in step:
                initialize_ts2vec(stage.module.encoder, step["pretrained"], stage.module.n_layers)
        self.wiring = [(step["id"], tuple(step["inputs"]), step.get("ports")) for step in plan]
        self.output = output
        self.frozen_stages = tuple(index for index, step in enumerate(plan) if step["frozen"])
        for index in self.frozen_stages:
            self.stages[index].requires_grad_(False).eval()
        if not any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError("The composition must have at least one trainable parameter.")

    def train(self, mode=True):
        super().train(mode)
        for index in self.frozen_stages:
            self.stages[index].eval()
        return self

    def forward(self, inputs):
        values = {"X": inputs["X"], "missing_mask": inputs["missing_mask"]}
        for stage, (stage_id, refs, ports) in zip(self.stages, self.wiring, strict=True):
            result = stage(*(values[ref] for ref in refs))
            if ports is None:
                values[stage_id] = result
            else:
                values.update({f"{stage_id}.{port}": tensor for port, tensor in zip(ports, result, strict=True)})
        return values[self.output]


def _output_id(spec, plan):
    return spec.get("output", plan[-1]["id"])


class _ComposedCore(ModelCore):
    def __init__(self, plan, output, training_loss, validation_metric):
        super().__init__()
        self.graph = _Graph(plan, output)
        self.training_loss = training_loss
        self.validation_metric = training_loss if type(validation_metric) is Criterion else validation_metric

    def forward(self, inputs: dict, calc_criterion: bool = False) -> dict:
        forecasting = self.graph(inputs)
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
    training_time_limit : int or None
        Wall-clock training limit in seconds, checked after every epoch; the best model so far is kept.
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
        training_time_limit: int | None = None,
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
        _, plan = _compile(spec)
        if spec["task"] != "forecasting":
            raise ValueError("ComposedForecaster needs a forecasting spec; use ComposedImputer for imputation")
        super().__init__(
            training_loss=training_loss,
            validation_metric=validation_metric,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            training_time_limit=training_time_limit,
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
        self.model = _ComposedCore(plan, _output_id(spec, plan), self.training_loss, self.validation_metric)
        self._print_model_size()
        self._send_model_to_given_device()
        self.optimizer = optimizer if isinstance(optimizer, Optimizer) else optimizer()
        self.optimizer.init_optimizer(filter(lambda parameter: parameter.requires_grad, self.model.parameters()))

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
            try:
                dataset = h5py.File(data, "r")
            except OSError as error:
                raise h5_read_refusal(error, data, error)
            with dataset:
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
        """Return the capabilities derived from this model's spec (see :func:`pypots.compose.derive_profile`)."""
        from .profile import derive_profile

        return derive_profile(self.spec)

    def load(self, path: str) -> None:
        """Load weights from a checkpoint with the same spec as this model."""
        _, state = _read_checkpoint(path, expected_spec=self.spec)
        self._restore(state)


class _ComposedImputerCore(ModelCore):
    def __init__(self, plan, output, ORT_weight, MIT_weight, training_loss, validation_metric):
        super().__init__()
        self.graph = _Graph(plan, output)
        self.training_loss = SaitsLoss(ORT_weight, MIT_weight, training_loss)
        self.validation_metric = self.training_loss if type(validation_metric) is Criterion else validation_metric

    def forward(self, inputs: dict, calc_criterion: bool = False) -> dict:
        X, missing_mask = inputs["X"], inputs["missing_mask"]
        reconstruction = self.graph(inputs)
        result = {
            "imputation": missing_mask * X + (1 - missing_mask) * reconstruction,
            "reconstruction": reconstruction,
        }
        if calc_criterion:
            X_ori, indicating_mask = inputs["X_ori"], inputs["indicating_mask"]
            if self.training:
                result["loss"], result["ORT_loss"], result["MIT_loss"] = self.training_loss(
                    reconstruction, X_ori, missing_mask, indicating_mask
                )
            else:
                result["metric"] = self.validation_metric(reconstruction, X_ori, indicating_mask)
        return result


class ComposedImputer(BaseNNImputer):
    """Impute with a linear sequence of PyPOTS catalog blocks.

    Training follows PyPOTS's SAITS-style imputers: observed values are reconstructed (ORT) and artificially masked
    values are imputed (MIT), with DatasetForSAITS supplying the artificial masks.

    Parameters
    ----------
    spec : dict
        Imputation composition v1. Static validation runs before construction.
    ORT_weight, MIT_weight : float
        Weights of the observed-reconstruction and masked-imputation losses.
    batch_size : int
        Samples per training or inference batch.
    epochs : int
        Maximum training epochs.
    patience : int or None
        Early-stopping patience.
    training_time_limit : int or None
        Wall-clock training limit in seconds, checked after every epoch; the best model so far is kept.
    training_loss, validation_metric : Criterion or type
        Mask-aware training and validation criteria.
    optimizer : Optimizer or type
        PyPOTS optimizer instance or class.
    num_workers : int
        Data-loading worker count.
    device : str, torch.device, list or None
        Device selection as in BaseNNImputer.
    enable_amp : bool
        Enable automatic mixed precision on supported devices.
    saving_path : str or None
        Directory for training checkpoints and logs.
    model_saving_strategy : str or None
        Checkpoint policy as in BaseNNImputer.
    verbose : bool
        Log training progress.
    """

    def __init__(
        self,
        spec: dict,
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
        enable_amp: bool = False,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
    ):
        _, plan = _compile(spec)
        if spec["task"] != "imputation":
            raise ValueError("ComposedImputer needs an imputation spec; use ComposedForecaster for forecasting")
        super().__init__(
            training_loss=training_loss,
            validation_metric=validation_metric,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            training_time_limit=training_time_limit,
            num_workers=num_workers,
            device=device,
            enable_amp=enable_amp,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )
        self.spec = deepcopy(spec)
        self.n_steps, self.n_features = self.spec["dims"]["T"], self.spec["dims"]["F"]
        self.ORT_weight, self.MIT_weight = ORT_weight, MIT_weight
        self.model = _ComposedImputerCore(
            plan, _output_id(spec, plan), ORT_weight, MIT_weight, self.training_loss, self.validation_metric
        )
        self._print_model_size()
        self._send_model_to_given_device()
        self.optimizer = optimizer if isinstance(optimizer, Optimizer) else optimizer()
        self.optimizer.init_optimizer(filter(lambda parameter: parameter.requires_grad, self.model.parameters()))

    def _check_data(self, data, name, file_type):
        def check(dataset):
            if "X" not in dataset:
                raise ValueError(f"{name} must contain 'X'")
            shape = np.shape(dataset["X"])
            if len(shape) != 3 or tuple(shape[1:]) != (self.n_steps, self.n_features):
                raise ValueError(f"{name}.X must be [samples, {self.n_steps}, {self.n_features}], got {shape}")

        if isinstance(data, str):
            if file_type != "hdf5":
                raise ValueError(f"{name} supports only hdf5 files, got {file_type!r}")
            try:
                dataset = h5py.File(data, "r")
            except OSError as error:
                raise h5_read_refusal(error, data, error)
            with dataset:
                check(dataset)
        else:
            check(data)

    def _assemble_input_for_training(self, data: list) -> dict:
        _indices, X, missing_mask, X_ori, indicating_mask = self._send_data_to_given_device(data)
        return {"X": X, "missing_mask": missing_mask, "X_ori": X_ori, "indicating_mask": indicating_mask}

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        _indices, X, missing_mask = self._send_data_to_given_device(data)
        return {"X": X, "missing_mask": missing_mask}

    def fit(self, train_set: dict | str, val_set: dict | str | None = None, file_type: str = "hdf5") -> None:
        """Check dimensions, then train with artificial masking as SAITS-style PyPOTS imputers do."""
        from torch.utils.data import DataLoader

        self._check_data(train_set, "train_set", file_type)
        train_loader = DataLoader(
            DatasetForSAITS(train_set, return_X_ori=False, return_y=False, file_type=file_type),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_loader = None
        if val_set is not None:
            self._check_data(val_set, "val_set", file_type)
            if not key_in_data_set("X_ori", val_set):
                raise ValueError("val_set must contain 'X_ori' for model validation.")
            val_loader = DataLoader(
                DatasetForSAITS(val_set, return_X_ori=True, return_y=False, file_type=file_type),
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
            )
        self._train_model(train_loader, val_loader)
        self.model.load_state_dict(self.best_model_dict)
        self._auto_save_model_if_necessary(confirm_saving=self.model_saving_strategy == "best")

    def predict(self, test_set: dict | str, file_type: str = "hdf5", **kwargs) -> dict:
        """Check dimensions and return the standard imputation result."""
        self._check_data(test_set, "test_set", file_type)
        return super().predict(test_set, file_type, **kwargs)

    def profile(self) -> dict:
        """Return the capabilities derived from this model's spec (see :func:`pypots.compose.derive_profile`)."""
        from .profile import derive_profile

        return derive_profile(self.spec)

    _restore = ComposedForecaster._restore
    load = ComposedForecaster.load


def _read_checkpoint(path, *, expected_spec=None):
    checkpoint, state = read_weights(path)
    metadata = checkpoint.get("hyperparameters")
    if not isinstance(metadata, dict) or "spec" not in metadata:
        raise refusal(
            ValueError("checkpoint does not contain a composed forecaster spec"),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "model_spec", "check": "missing"},
        )
    spec = metadata["spec"]
    validate_spec(spec)
    if expected_spec is not None and spec != expected_spec:
        raise refusal(
            ValueError(
                "checkpoint spec does not match the requested spec. Set --model-spec to the spec used to train it."
            ),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "model_spec", "check": "binding"},
        )
    return spec, state


def _composed_class(task):
    if task == "classification":
        from .classification import ComposedClassifier

        return ComposedClassifier
    return ComposedImputer if task == "imputation" else ComposedForecaster


def load_composed(
    path, *, expected_spec=None, **runtime_args
) -> "ComposedForecaster | ComposedImputer | ComposedClassifier":
    """Rebuild a composed model from a checkpoint and restore it in eval mode.

    Parameters
    ----------
    path : str or os.PathLike
        A PyPOTS checkpoint saved by a composed model.
    expected_spec : dict, optional
        Require the checkpoint to contain this spec before building the graph.
    **runtime_args : dict
        Runtime settings such as device and batch_size passed to the constructor.
    """
    spec, state = _read_checkpoint(path, expected_spec=expected_spec)
    # The composed checkpoint already contains the stage weights.
    architecture = deepcopy(spec)
    for stage in architecture["stages"]:
        stage.pop("pretrained", None)
    model = _composed_class(spec["task"])(architecture, **runtime_args)
    model.spec = spec
    model._restore(state)
    return model


def _artifact_factory(model_class):
    def build(spec, **kwargs):
        # Composed artifacts embed every stage's weights, so restoration never reloads a pretrained source.
        architecture = deepcopy(spec)
        for stage in architecture["stages"]:
            stage.pop("pretrained", None)
        model = model_class(architecture, **kwargs)
        model.spec = spec
        return model

    return build


# Composed models live outside the task packages, so register them for constructor capture and artifact restoration.
register_model_restorer("forecasting", ComposedForecaster, factory=_artifact_factory(ComposedForecaster))
register_model_restorer("imputation", ComposedImputer, factory=_artifact_factory(ComposedImputer))

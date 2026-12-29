"""Train a classifier built from PyPOTS catalog blocks."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from copy import deepcopy

import torch

from ..classification.base import BaseNNClassifier
from ..nn.modules import Criterion, ModelCore
from ..nn.modules.loss import CrossEntropy
from ..optim import Adam
from ..optim.base import Optimizer
from ..utils.artifact_registry import register_model_restorer
from .model import ComposedForecaster, ComposedImputer, _artifact_factory, _Graph, _output_id
from .spec import _compile


class _ComposedClassifierCore(ModelCore):
    def __init__(self, plan, output, training_loss, validation_metric):
        super().__init__()
        self.graph = _Graph(plan, output)
        self.training_loss = training_loss
        self.validation_metric = training_loss if type(validation_metric) is Criterion else validation_metric

    def forward(self, inputs: dict, calc_criterion: bool = False) -> dict:
        logits = self.graph(inputs)
        result = {"logits": logits, "classification_proba": torch.softmax(logits, dim=1)}
        if calc_criterion:
            criterion = self.training_loss if self.training else self.validation_metric
            result["loss" if self.training else "metric"] = criterion(logits, inputs["y"])
        return result


class ComposedClassifier(BaseNNClassifier):
    """Classify time series with a v1 composition graph.

    Parameters
    ----------
    spec : dict
        Classification composition spec with dimensions T, F and N_CLASSES.
        The output must be one vector of class logits per sample.
    optimizer : Optimizer or type, default=Adam
        Optimizer instance or class to instantiate.
    training_loss : Criterion or type, default=CrossEntropy
        Loss computed from the class logits and integer labels.
    validation_metric : Criterion or type, default=Criterion
        Metric computed from the class logits and integer labels. The default
        uses the training loss.
    **runtime_args
        Training and device settings accepted by BaseNNClassifier. The default
        batch size is 32 and the default epoch count is 100.
    """

    def __init__(
        self,
        spec: dict,
        *,
        optimizer: Optimizer | type = Adam,
        training_loss: Criterion | type = CrossEntropy,
        validation_metric: Criterion | type = Criterion,
        batch_size: int = 32,
        epochs: int = 100,
        **runtime_args,
    ):
        _, plan = _compile(spec)
        if spec["task"] != "classification":
            raise ValueError("ComposedClassifier needs a classification spec")
        dims = spec["dims"]
        super().__init__(
            n_classes=dims["N_CLASSES"],
            training_loss=training_loss,
            validation_metric=validation_metric,
            batch_size=batch_size,
            epochs=epochs,
            **runtime_args,
        )
        self.spec = deepcopy(spec)
        self.n_steps, self.n_features = dims["T"], dims["F"]
        self.model = _ComposedClassifierCore(plan, _output_id(spec, plan), self.training_loss, self.validation_metric)
        self._print_model_size()
        self._send_model_to_given_device()
        self.optimizer = optimizer if isinstance(optimizer, Optimizer) else optimizer()
        self.optimizer.init_optimizer(filter(lambda parameter: parameter.requires_grad, self.model.parameters()))

    _check_data = ComposedImputer._check_data
    _restore = ComposedForecaster._restore
    load = ComposedForecaster.load
    profile = ComposedForecaster.profile

    def fit(self, train_set: dict | str, val_set: dict | str | None = None, file_type: str = "hdf5") -> None:
        """Check input dimensions, then fit with the standard classifier loop."""
        self._check_data(train_set, "train_set", file_type)
        if val_set is not None:
            self._check_data(val_set, "val_set", file_type)
        super().fit(train_set, val_set, file_type)

    def predict(self, test_set: dict | str, file_type: str = "hdf5", **kwargs) -> dict:
        """Return class labels, probabilities and logits for dict or HDF5 inputs."""
        self._check_data(test_set, "test_set", file_type)
        return super().predict(test_set, file_type, **kwargs)


register_model_restorer("classification", ComposedClassifier, factory=_artifact_factory(ComposedClassifier))

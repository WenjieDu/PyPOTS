"""
The implementation of TimesNet for the partially-observed time-series classification task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch

from ...nn.modules.loss import Criterion, CrossEntropy
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNClassifier
from .core import _TimesNet


class TimesNet(BaseNNClassifier):
    """The PyTorch implementation of the TimesNet classification model :cite:`wu2023timesnet`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_classes :
        The number of classes in the classification task.

    n_layers :
        The number of layers in the TimesNet model.

    top_k :
        The number of top-k amplitude values to be selected to  obtain the most significant frequencies.

    d_model :
        The dimension of the model.

    d_ffn :
        The dimension of the feed-forward network.

    n_kernels :
        The number of 2D kernels (2D convolutional layers) to use in the submodule InceptionBlockV1.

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
        If not given, will use the default loss from the original paper as the metric.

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
        X is [samples, steps, features]; fixed trained feature meaning/order and supported sequence length must
        match.

        Evidence: ``api=classification/timesnet/model.py::TimesNet``, ``dataset=data/dataset/base.py::BaseDataset``

    nan_input : supported, source_inspected
        BaseDataset zero-fills NaN and provides a mask. This classification core reads X but does not pass
        missing_mask to its embedding/backbone; zero filling is not explicit missingness modeling.

        Evidence: ``api=classification/timesnet/model.py::TimesNet``,
        ``base=classification/base.py::BaseNNClassifier``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=classification/timesnet/core.py::_TimesNet``,
        ``backbone=nn/modules/timesnet/backbone.py::BackboneTimesNet``

    physical_time_input : unsupported, source_inspected
        Ordered record positions; neither fit/predict nor the inspected data path consumes actual timestamps or
        physical deltas.

        Evidence: ``api=classification/timesnet/model.py::TimesNet``,
        ``base=classification/base.py::BaseNNClassifier``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=classification/timesnet/core.py::_TimesNet``,
        ``backbone=nn/modules/timesnet/backbone.py::BackboneTimesNet``

    time_delta : unsupported, source_inspected
        No public input for user-supplied physical deltas; positions are not elapsed time.

        Evidence: ``api=classification/timesnet/model.py::TimesNet``,
        ``base=classification/base.py::BaseNNClassifier``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``core=classification/timesnet/core.py::_TimesNet``,
        ``backbone=nn/modules/timesnet/backbone.py::BackboneTimesNet``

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

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_classes: int,
        n_layers: int,
        top_k: int,
        d_model: int,
        d_ffn: int,
        n_kernels: int,
        dropout: float = 0,
        batch_size: int = 32,
        epochs: int = 100,
        patience: int | None = None,
        training_time_limit: int | None = None,
        training_loss: Criterion | type = CrossEntropy,
        validation_metric: Criterion | type = CrossEntropy,
        optimizer: Optimizer | type = Adam,
        num_workers: int = 0,
        device: str | torch.device | list | None = None,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
    ):
        super().__init__(
            n_classes=n_classes,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            training_time_limit=training_time_limit,
            training_loss=training_loss,
            validation_metric=validation_metric,
            num_workers=num_workers,
            device=device,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )

        self.n_steps = n_steps
        self.n_features = n_features
        self.n_layers = n_layers
        self.top_k = top_k
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.n_kernels = n_kernels
        self.dropout = dropout

        # set up the model
        self.model = _TimesNet(
            n_classes=self.n_classes,
            n_layers=self.n_layers,
            n_steps=self.n_steps,
            n_features=self.n_features,
            top_k=self.top_k,
            d_model=self.d_model,
            d_ffn=self.d_ffn,
            n_kernels=self.n_kernels,
            dropout=self.dropout,
            training_loss=self.training_loss,
            validation_metric=self.validation_metric,
        )
        self._send_model_to_given_device()
        self._print_model_size()

        # set up the optimizer
        if isinstance(optimizer, Optimizer):
            self.optimizer = optimizer
        else:
            self.optimizer = optimizer()
            assert isinstance(self.optimizer, Optimizer)
        self.optimizer.init_optimizer(self.model.parameters())

"""
The implementation of TimeLLM for the partially-observed time-series forecasting task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

from copy import deepcopy

import torch

from ...nn.modules.loss import MSE, Criterion
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNForecaster
from .core import _TimeLLM


class TimeLLM(BaseNNForecaster):
    """The PyTorch implementation of the TimeLLM forecasting model :cite:`jin2024timellm`.

    Parameters
    ----------
    n_steps :
        The number of time steps in the time-series data sample.

    n_features :
        The number of features in the time-series data sample.

    n_pred_steps :
        The number of steps in the forecasting time series.

    n_pred_features :
        The number of features in the forecasting time series.

    term :
        The forecasting term, which can be either 'long' or 'short'.

    llm_model_type :
        The type of the LLM model. It can be one of  ["LLaMA", "GPT2", "BERT"].

    n_layers :
        The number of layers in the TimeLLM model.

    patch_size :
        The length of the patch for the TimeLLM model.

    patch_stride :
        The stride for the patching process in the TimeLLM model.

    d_llm :
        The dimension of the LLM model.
        Given llm_model_type, it should be 4096 for LLaMA, 768 for GPT2 and BERT.

    d_model :
        The dimension of the model.

    d_ffn :
        The dimension of the feed-forward network.

    n_heads :
        The number of heads in each layer of TimeLLM.

    dropout :
        The dropout rate for the model.

    domain_prompt_content :
        The prompt content for the domain knowledge.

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

        Evidence: ``api=forecasting/timellm/model.py::TimeLLM``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/timellm/core.py::_TimeLLM``

    nan_input : supported, source_inspected
        BaseDataset zero-fills NaNs; RevIN receives values only and the forecast prompt omits the provided missing
        mask.

        Evidence: ``api=forecasting/timellm/model.py::TimeLLM``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/timellm/core.py::_TimeLLM``,
        ``backbone=nn/modules/timellm/backbone.py::BackboneTimeLLM``,
        ``patch=nn/modules/patchtst/layers.py::PatchEmbedding``,
        ``head=nn/modules/patchtst/layers.py::FlattenHead``, ``revin=nn/modules/revin/layers.py::RevIN``

    physical_time_input : unsupported, source_inspected
        The public fit/predict path assembles values and masks, not user timestamps; the horizon uses record
        positions.

        Evidence: ``api=forecasting/timellm/model.py::TimeLLM``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/timellm/core.py::_TimeLLM``,
        ``backbone=nn/modules/timellm/backbone.py::BackboneTimeLLM``,
        ``patch=nn/modules/patchtst/layers.py::PatchEmbedding``,
        ``head=nn/modules/patchtst/layers.py::FlattenHead``, ``revin=nn/modules/revin/layers.py::RevIN``

    time_delta : unsupported, source_inspected
        No user-supplied physical elapsed-time input is assembled for this model.

        Evidence: ``api=forecasting/timellm/model.py::TimeLLM``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/timellm/core.py::_TimeLLM``,
        ``backbone=nn/modules/timellm/backbone.py::BackboneTimeLLM``,
        ``patch=nn/modules/patchtst/layers.py::PatchEmbedding``,
        ``head=nn/modules/patchtst/layers.py::FlattenHead``, ``revin=nn/modules/revin/layers.py::RevIN``

    all_empty_window : unknown, documented
        No numerical verification of entirely unobserved histories.

        Evidence: none

    variable_length_padding : unknown, documented
        The public model configures a history length; missingness masks do not establish ragged-length support.

        Evidence: none

    quality_on_irregular_data : unknown, documented
        No irregular-sampling quality evaluation was performed.

        Evidence: none

    channel_mixing : unknown, source_inspected
        Channels are folded into separate rows, but shared prompt padding can affect sequence positions. Strict
        cross-channel invariance is not established.

        Evidence: ``api=forecasting/timellm/model.py::TimeLLM``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/timellm/core.py::_TimeLLM``,
        ``backbone=nn/modules/timellm/backbone.py::BackboneTimeLLM``,
        ``patch=nn/modules/patchtst/layers.py::PatchEmbedding``,
        ``head=nn/modules/patchtst/layers.py::FlattenHead``, ``revin=nn/modules/revin/layers.py::RevIN``

    covariate_use : unsupported, source_inspected
        Forecasting produces every input channel; no target-only slice or future covariate input is applied, and
        there is no explicit joint conditioning on other histories.

        Evidence: ``api=forecasting/timellm/model.py::TimeLLM``, ``base=forecasting/base.py::BaseNNForecaster``,
        ``dataset=data/dataset/base.py::BaseDataset``, ``core=forecasting/timellm/core.py::_TimeLLM``,
        ``backbone=nn/modules/timellm/backbone.py::BackboneTimeLLM``,
        ``patch=nn/modules/patchtst/layers.py::PatchEmbedding``,
        ``head=nn/modules/patchtst/layers.py::FlattenHead``, ``revin=nn/modules/revin/layers.py::RevIN``

    Profile details
    ---------------
    inputs.targets
        "X_pred [samples, n_pred_steps, n_features]; the backbone returns all input channels regardless of
        n_pred_features."

    outputs.description
        "forecasting: [samples, n_pred_steps, n_features]"

    limitations.omit
        [3]

    limitations.add
        ["Uses a language-model backbone and tokenizer; cached resources are required offline.", "The constructor
        accepts n_pred_features, but the forecast core returns all channels. Subset targets are not implemented by
        the observed forward path."]

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_pred_steps: int,
        n_pred_features: int,
        term: str,
        llm_model_type: str,
        n_layers: int,
        patch_size: int,
        patch_stride: int,
        d_llm: int,
        d_model: int,
        d_ffn: int,
        n_heads: int,
        dropout: float,
        domain_prompt_content: str,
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
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.d_llm = d_llm
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.llm_model_type = llm_model_type
        self.dropout = dropout
        self.domain_prompt_content = domain_prompt_content

        # set up the model
        self.model = _TimeLLM(
            n_steps=self.n_steps,
            n_features=self.n_features,
            n_pred_steps=self.n_pred_steps,
            n_pred_features=self.n_pred_features,
            term=self.term,
            n_layers=self.n_layers,
            patch_size=self.patch_size,
            patch_stride=self.patch_stride,
            d_model=self.d_model,
            d_ffn=self.d_ffn,
            d_llm=self.d_llm,
            n_heads=self.n_heads,
            llm_model_type=self.llm_model_type,
            dropout=self.dropout,
            domain_prompt_content=self.domain_prompt_content,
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

    def _organize_content_to_save(self):
        from ...version import __version__ as pypots_version

        if isinstance(self.device, list):
            # to save a DataParallel model generically, save the model.module.state_dict()
            model_state_dict = deepcopy(self.model.module.state_dict())
        else:
            model_state_dict = deepcopy(self.model.state_dict())
        model_state_dict = {k: v for k, v in model_state_dict.items() if "llm" not in k}

        all_attrs = {}
        all_attrs["model_state_dict"] = model_state_dict
        all_attrs["pypots_version"] = pypots_version
        return all_attrs

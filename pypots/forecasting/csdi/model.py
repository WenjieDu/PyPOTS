"""
The implementation of CSDI for the partially-observed time-series forecasting task.

"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import torch
from torch.utils.data import DataLoader

from pypots.nn.modules.loss import Criterion

from ...data.checking import key_in_data_set
from ...nn.functional import gather_listed_dicts
from ...optim.adam import Adam
from ...optim.base import Optimizer
from ..base import BaseNNForecaster
from .core import _CSDI
from .data import DatasetForCSDI, TestDatasetForCSDI


class CSDI(BaseNNForecaster):
    """The PyTorch implementation of the CSDI model :cite:`tashiro2021csdi`.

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

    n_layers :
        The number of layers in the CSDI model.

    n_heads :
        The number of heads in the multi-head attention mechanism.

    n_channels :
        The number of residual channels.

    d_time_embedding :
        The dimension number of the time (temporal) embedding.

    d_feature_embedding :
        The dimension number of the feature embedding.

    d_diffusion_embedding :
        The dimension number of the diffusion embedding.

    is_unconditional :
        Whether the model is unconditional or conditional.

    target_strategy :
        The strategy for selecting the target for the diffusion process. It has to be one of ["mix", "random"].

    n_diffusion_steps :
        The number of the diffusion step T in the original paper.

    schedule:
        The schedule for other noise levels. It has to be one of ["quad", "linear"].

    beta_start:
        The minimum noise level.

    beta_end:
        The maximum noise level.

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
        X is [samples, steps, features]; the constructor requires n_pred_features == n_features.

        Evidence: ``api=forecasting/csdi/model.py::CSDI``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=forecasting/csdi/data.py::DatasetForCSDI``,
        ``test_dataset=forecasting/csdi/data.py::TestDatasetForCSDI``, ``core=forecasting/csdi/core.py::_CSDI``,
        ``backbone=nn/modules/csdi/backbone.py::BackboneCSDI``,
        ``residual=nn/modules/csdi/layers.py::CsdiResidualBlock``

    nan_input : supported, source_inspected
        Datasets zero-fill NaNs and construct conditioning/indicating masks; the diffusion core uses the mask and
        feature/time side information.

        Evidence: ``api=forecasting/csdi/model.py::CSDI``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=forecasting/csdi/data.py::DatasetForCSDI``,
        ``test_dataset=forecasting/csdi/data.py::TestDatasetForCSDI``, ``core=forecasting/csdi/core.py::_CSDI``,
        ``backbone=nn/modules/csdi/backbone.py::BackboneCSDI``,
        ``residual=nn/modules/csdi/layers.py::CsdiResidualBlock``

    physical_time_input : unsupported, source_inspected
        Both task datasets construct observed_tp using torch.arange over history plus horizon, not supplied physical
        timestamps.

        Evidence: ``api=forecasting/csdi/model.py::CSDI``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=forecasting/csdi/data.py::DatasetForCSDI``,
        ``test_dataset=forecasting/csdi/data.py::TestDatasetForCSDI``, ``core=forecasting/csdi/core.py::_CSDI``,
        ``backbone=nn/modules/csdi/backbone.py::BackboneCSDI``,
        ``residual=nn/modules/csdi/layers.py::CsdiResidualBlock``

    time_delta : unsupported, source_inspected
        The generated time embedding uses record positions, not user-provided elapsed-time units.

        Evidence: ``api=forecasting/csdi/model.py::CSDI``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=forecasting/csdi/data.py::DatasetForCSDI``,
        ``test_dataset=forecasting/csdi/data.py::TestDatasetForCSDI``, ``core=forecasting/csdi/core.py::_CSDI``,
        ``backbone=nn/modules/csdi/backbone.py::BackboneCSDI``,
        ``residual=nn/modules/csdi/layers.py::CsdiResidualBlock``

    all_empty_window : unknown, documented
        No numerical verification for entirely unobserved histories.

        Evidence: none

    variable_length_padding : unknown, documented
        Diffusion masks are not a verified ragged-length interface.

        Evidence: none

    quality_on_irregular_data : unknown, documented
        No irregular-sampling quality evaluation was performed.

        Evidence: none

    channel_mixing : supported, source_inspected
        Residual blocks apply feature attention over K channels at each record position; the diffusion forecast
        couples them.

        Evidence: ``api=forecasting/csdi/model.py::CSDI``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=forecasting/csdi/data.py::DatasetForCSDI``,
        ``test_dataset=forecasting/csdi/data.py::TestDatasetForCSDI``, ``core=forecasting/csdi/core.py::_CSDI``,
        ``backbone=nn/modules/csdi/backbone.py::BackboneCSDI``,
        ``residual=nn/modules/csdi/layers.py::CsdiResidualBlock``

    covariate_use : unsupported, source_inspected
        All input features must be forecast targets; no distinct non-target subset or future covariate interface is
        provided.

        Evidence: ``api=forecasting/csdi/model.py::CSDI``, ``dataset=data/dataset/base.py::BaseDataset``,
        ``task_dataset=forecasting/csdi/data.py::DatasetForCSDI``,
        ``test_dataset=forecasting/csdi/data.py::TestDatasetForCSDI``, ``core=forecasting/csdi/core.py::_CSDI``,
        ``backbone=nn/modules/csdi/backbone.py::BackboneCSDI``,
        ``residual=nn/modules/csdi/layers.py::CsdiResidualBlock``

    Profile details
    ---------------
    inputs.targets
        "X_pred [samples, n_pred_steps, n_features] for fitting/validation; TestDatasetForCSDI also inherits
        return_X_pred=True."

    outputs.description
        "forecasting: [samples, n_sampling_times, n_pred_steps, n_features]"

    limitations.add
        ["Prediction constructs TestDatasetForCSDI whose parent requires X_pred although prediction appends zero
        placeholders instead of using its target values.", "Historical masking can use for_pattern_mask or the
        previous sample's missingness pattern."]

    """

    def __init__(
        self,
        n_steps: int,
        n_features: int,
        n_pred_steps: int,
        n_pred_features: int,
        n_layers: int,
        n_heads: int,
        n_channels: int,
        d_time_embedding: int,
        d_feature_embedding: int,
        d_diffusion_embedding: int,
        n_diffusion_steps: int = 50,
        target_strategy: str = "random",
        is_unconditional: bool = False,
        schedule: str = "quad",
        beta_start: float = 0.0001,
        beta_end: float = 0.5,
        batch_size: int = 32,
        epochs: int = 100,
        patience: int | None = None,
        training_time_limit: int | None = None,
        optimizer: Optimizer | type = Adam,
        num_workers: int = 0,
        device: str | torch.device | list | None = None,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
    ):
        super().__init__(
            training_loss=Criterion,
            validation_metric=Criterion,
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
        assert n_pred_features == n_features, (
            f"currently n_pred_features of CSDI forecasting model should be equal to n_features, "
            f"but got {n_pred_features} and {n_features}."
        )
        assert target_strategy in ["mix", "random"]
        assert schedule in ["quad", "linear"]
        self.n_steps = n_steps
        self.n_features = n_features
        self.n_pred_steps = n_pred_steps
        self.n_pred_features = n_pred_features
        self.target_strategy = target_strategy

        # set up the model
        self.model = _CSDI(
            n_features=n_features,
            n_pred_features=n_features,
            n_layers=n_layers,
            n_heads=n_heads,
            n_channels=n_channels,
            d_time_embedding=d_time_embedding,
            d_feature_embedding=d_feature_embedding,
            d_diffusion_embedding=d_diffusion_embedding,
            is_unconditional=is_unconditional,
            n_diffusion_steps=n_diffusion_steps,
            schedule=schedule,
            beta_start=beta_start,
            beta_end=beta_end,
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

    def _assemble_input_for_training(self, data: list) -> dict:
        (
            _indices,
            X_ori,
            indicating_mask,
            cond_mask,
            observed_tp,
            feature_id,
        ) = self._send_data_to_given_device(data)

        inputs = {
            "X_ori": X_ori.permute(0, 2, 1),  # ori observed part for model hint
            "indicating_mask": indicating_mask.permute(0, 2, 1),  # for loss calc
            "cond_mask": cond_mask.permute(0, 2, 1),  # for masking X_ori
            "observed_tp": observed_tp,
            "feature_id": feature_id,
        }
        return inputs

    def _assemble_input_for_validating(self, data: list) -> dict:
        return self._assemble_input_for_training(data)

    def _assemble_input_for_testing(self, data: list) -> dict:
        (
            _indices,
            X,
            cond_mask,
            observed_tp,
            feature_id,
        ) = self._send_data_to_given_device(data)

        inputs = {
            "X": X.permute(0, 2, 1),  # for model input
            "cond_mask": cond_mask.permute(0, 2, 1),  # missing mask
            "observed_tp": observed_tp,
            "feature_id": feature_id,
        }
        return inputs

    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
        n_sampling_times: int = 1,
    ) -> None:
        # Step 1: wrap the input data with classes Dataset and DataLoader
        train_dataset = DatasetForCSDI(
            train_set,
            file_type=file_type,
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        val_dataloader = None
        if val_set is not None:
            if not key_in_data_set("X_pred", val_set):
                raise ValueError("val_set must contain 'X_pred' for model validation.")
            val_dataset = DatasetForCSDI(
                val_set,
                file_type=file_type,
            )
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

    @torch.no_grad()
    def predict(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
        n_sampling_times: int = 1,
    ) -> dict:
        """Make predictions for the input data with the trained model.

        Parameters
        ----------
        test_set :
            The test dataset for model to process, should be a dictionary including keys as 'X',
            or a path string locating a data file supported by PyPOTS (e.g. h5 file).
            If it is a dict, X should be array-like with shape [n_samples, n_steps, n_features],
            which is the time-series data for processing.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include 'X' key.

        file_type :
            The type of the given file if test_set is a path string.

        n_sampling_times:
            The number of sampling times for the model to sample from the diffusion process.

        Returns
        -------
        result_dict :
            The dictionary containing the forecasting results as key 'forecasting' and latent variables if necessary.

        """
        assert n_sampling_times > 0, "n_sampling_times should be greater than 0."

        self.model.eval()  # set the model to evaluation mode

        # Step 1: wrap the input data with classes Dataset and DataLoader
        test_dataset = TestDatasetForCSDI(
            test_set,
            self.n_pred_steps,
            self.n_pred_features,
            file_type=file_type,
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

        # Step 2: process the data with the model
        dict_result_collector = []
        for idx, data in enumerate(test_dataloader):
            inputs = self._assemble_input_for_testing(data)
            results = self.model(
                inputs,
                n_sampling_times=n_sampling_times,
            )
            dict_result_collector.append(results)

        # Step 3: output collection and return
        result_dict = gather_listed_dicts(dict_result_collector)
        forecasting_data = result_dict["forecasting"][:, :, -self.n_pred_steps :]
        result_dict["forecasting"] = forecasting_data  # [bz, n_sampling_times, n_pred_steps, n_features]

        return result_dict

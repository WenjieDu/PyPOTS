"""
The base (abstract) classes for models in PyPOTS.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import functools
import inspect
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from copy import deepcopy
from datetime import datetime

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .nn.functional import autocast
from .nn.modules.loss import Criterion
from .nn.modules.metric import PR_AUC, ROC_AUC
from .utils.artifact import new_metadata, utc_timestamp
from .utils.artifact_capture import attach_training, capture_constructor
from .utils.checkpoint import load_checkpoint, save_checkpoint
from .utils.devices import (
    check_device_availability,
    contains_full_sequence_rnn,
    get_available_device_type,
    parse_device_string,
    supports_device,
)
from .utils.distributed import all_reduce_mean, ddp_is_initialized, ddp_rank
from .utils.file import create_dir_if_not_exist
from .utils.logging import logger, quiet_logging
from .utils.refusals import classified, refusal
from .utils.training_record import TrainingRecord, cpu_model_state, epoch_loss_values, training_history

# public entry points whose logging follows the model's own ``verbose`` setting
_VERBOSITY_SCOPED = (
    "fit",
    "predict",
    "impute",
    "classify",
    "forecast",
    "cluster",
    "detect",
    "represent",
    "predict_proba",
    "save",
    "load",
)


def _scope_to_verbosity(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with quiet_logging(not getattr(self, "verbose", True)):
            return method(self, *args, **kwargs)

    wrapper._pypots_verbosity_scoped = True
    return wrapper


def _scope_init_to_verbosity(init):
    signature = inspect.signature(init)

    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        try:
            arguments = signature.bind_partial(self, *args, **kwargs).arguments
        except TypeError:
            arguments = {}
        verbose = arguments.get("verbose", getattr(signature.parameters.get("verbose"), "default", True))
        with quiet_logging(verbose is False):
            init(self, *args, **kwargs)

    wrapper._pypots_verbosity_scoped = True
    return wrapper


class BaseModel(ABC):
    """The base model class for all model implementations.

    Parameters
    ----------
    device :
        The device for the model to run on, as a string, a :class:`torch.device` object, or a list of them.
        If None, PyPOTS selects CUDA, then Ascend NPU, then CPU, depending on availability.
        Use ``"cuda:0"``, ``"npu:0"``, or ``"cpu"`` to select a specific backend/device.
        Ascend NPU requires a compatible torch-npu and CANN environment; model and operator support may vary.
        For compatible neural-network models, a CUDA device list uses DataParallel; for DDP training,
        pass a single device per process and use :func:`pypots.utils.distributed.run_ddp_fit`.

    enable_amp :
        Whether to enable automatic mixed precision (AMP), default as False.
        If the implemented model is based on LLMs that need large-scale operation and AMP, please set it as True.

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

    Attributes
    ----------
    model : object, default = None
        The underlying model or algorithm to finish the task.

    summary_writer : None or torch.utils.tensorboard.SummaryWriter,  default = None,
        The event writer to save training logs. Default as None. It only works when parameter `tb_file_saving_path` is
        given, otherwise the training events won't be saved.

        It is designed as being set up while initializing the model because it's created to
        1). help visualize the model's training procedure (during training not after) and
        2). assist users to optimize the model's hyperparameters.
        If only setting it up after training with a function like setter(), it cannot achieve the 1st purpose.

    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        capture_constructor(cls)
        # ``verbose=False`` silences INFO logs only while this model builds and runs, not for the whole process
        for name in ("__init__", *_VERBOSITY_SCOPED):
            method = cls.__dict__.get(name)
            if callable(method) and not getattr(method, "_pypots_verbosity_scoped", False):
                scope = _scope_init_to_verbosity if name == "__init__" else _scope_to_verbosity
                setattr(cls, name, scope(method))

    def __init__(
        self,
        device: str | torch.device | list | None = None,
        enable_amp: bool = False,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
    ):
        saving_strategies = [None, "best", "better", "all"]
        assert model_saving_strategy in saving_strategies, (
            f"saving_strategy must be one of {saving_strategies}, but got f{model_saving_strategy}."
        )
        if saving_path is not None and saving_strategies is None:
            logger.warning("‼️ saving_path is given, but model_saving_strategy is None. No model file will be saved.")

        self.device = None  # set up with _setup_device() below
        self.saving_path = None  # set up with _setup_path() below
        self.model_saving_strategy = model_saving_strategy
        self.verbose = verbose

        # default as false, determine in _setup_device() with consideration on enable_amp and cuda availability
        self.amp_enabled = False
        self.enable_amp = enable_amp

        self.model = None
        self.summary_writer = None
        self._artifact_created_timestamp = utc_timestamp()

        # set up the device for model running below
        self._setup_device(device)

        # set up saving_path to save the trained model and training logs
        self._setup_path(saving_path)

    def _setup_device(self, device: None | str | torch.device | list) -> None:
        if device is None:
            # if it is None, probe for an accelerator: cuda first, then npu, cpu as the fallback
            device_type = get_available_device_type()
            self.device = torch.device(device_type)
            logger.info(f"No given device, using default device: {self.device}")
        else:
            if isinstance(device, str):
                self.device = parse_device_string(device)
            elif isinstance(device, torch.device):
                self.device = device
            elif isinstance(device, list):
                if len(device) == 0:
                    raise ValueError("The list of devices should have at least 1 device, but got 0.")
                elif len(device) == 1:
                    return self._setup_device(device[0])
                # parallely training on multiple devices

                # ensure the list is not empty
                device_list = []
                for idx, d in enumerate(device):
                    if isinstance(d, str):
                        device_list.append(parse_device_string(d))
                    elif isinstance(d, torch.device):
                        device_list.append(d)
                    else:
                        raise classified(
                            TypeError(
                                f"Devices in the list should be str or torch.device, "
                                f"but the device with index {idx} is {type(d)}."
                            ),
                            "INPUT",
                        )
                # all devices in the list must be of the same type
                device_types = {d.type for d in device_list}
                assert len(device_types) == 1, (
                    f"Devices in the list should be of the same type, but got {device_types}."
                )
                list_device_type = device_list[0].type
                assert supports_device(list_device_type), (
                    f"The feature of training on multiple devices currently only support "
                    f"{'CUDA and NPU' if list_device_type not in ('cuda', 'npu') else list_device_type.upper()} devices, "
                    f"but got {list_device_type}."
                )
                if len(device_list) > 1:
                    self.device = device_list
                else:
                    self.device = device_list[0]
            else:
                raise classified(
                    TypeError(
                        f"device should be str/torch.device/a list containing str or torch.device, but got {type(device)}"
                    ),
                    "INPUT",
                )

            logger.info(f"Using the given device: {self.device}")

        # check availability if using an accelerator (cuda or npu)
        device_type = self.device[0].type if isinstance(self.device, list) else self.device.type
        if device_type in ("cuda", "npu"):
            check_device_availability(device_type)

        if os.getenv("ENABLE_AMP", ""):
            if self.enable_amp:
                if device_type in ("cuda", "npu"):
                    self.amp_enabled = True
                else:
                    logger.warning(
                        "‼️ You are trying to use AMP, but no accelerator (CUDA/NPU) "
                        "is available in your environment. AMP will be disabled."
                    )
            else:
                logger.warning(
                    f"‼️ You are trying to use AMP, but the model {self.__class__.__name__} "
                    "does not support AMP operation. AMP will be disabled."
                )

    def _setup_path(self, saving_path) -> None:
        MODEL_NO_NEED_TO_SAVE = [
            "LOCF",
            "Median",
            "Mean",
        ]
        # if the model is no need to save (e.g. LOCF), then skip the following steps
        if self.__class__.__name__ in MODEL_NO_NEED_TO_SAVE:
            return

        if isinstance(saving_path, os.PathLike):  # e.g. a pathlib.Path
            saving_path = os.fsdecode(saving_path)

        if isinstance(saving_path, str):
            # get the current time to append to saving_path,
            # so you can use the same saving_path to run multiple times
            # and also be aware of when they were run
            time_now = datetime.now().__format__("%Y%m%d_T%H%M%S")
            # the actual saving_path for saving both the best model and the tensorboard file
            self.saving_path = os.path.join(saving_path, time_now)

            # initialize self.summary_writer only if saving_path is given and not None
            # otherwise self.summary_writer will be None and the training log won't be saved
            tb_saving_path = os.path.join(self.saving_path, "tensorboard")
            self.summary_writer = SummaryWriter(
                tb_saving_path,
                filename_suffix=".pypots",
            )
            logger.info(f"Model files will be saved to {self.saving_path}")
            logger.info(f"Tensorboard file will be saved to {tb_saving_path}")
        else:
            logger.warning("‼️ saving_path not given. Model files and tensorboard file will not be saved.")

    def _training_time_is_up(self, started: float) -> bool:
        """Whether training_time_limit has been reached; under DDP, every rank stops if any rank has."""
        remaining = getattr(self, "_backtest_budget_remaining", None)
        if self.training_time_limit is None and remaining is None:
            return False
        reached = float(
            (remaining is not None and remaining() <= 0)
            or (self.training_time_limit is not None and time.monotonic() - started >= self.training_time_limit)
        )
        if ddp_is_initialized():
            reached = all_reduce_mean(reached)
        return reached > 0

    def _stop_before_backtest_epoch(self, record) -> bool:
        remaining = getattr(self, "_backtest_budget_remaining", None)
        if remaining is None:
            return False
        reached = float(remaining() <= 0)
        if ddp_is_initialized():
            reached = all_reduce_mean(reached)
        if reached <= 0:
            return False
        self.training_time_exceeded = True
        record.stop("time_limit")
        return True

    def _sync_epoch_loss_if_ddp(self, mean_loss: float) -> float:
        """Average the per-epoch training/validation metric across DDP ranks.

        Without this, each rank decides early stopping on its own shard-local
        metric; one rank can then exit the epoch loop while others still expect
        its gradient all-reduces, hanging the job. Averaging makes patience,
        best_epoch and best_model_dict decisions bit-identical on every rank.
        No-op in plain single-process runs.
        """
        if not ddp_is_initialized():
            return mean_loss
        return all_reduce_mean(mean_loss)

    @property
    def _autocast_device_type(self) -> str:
        """Device type the AMP autocast context must target: the model's actual
        training device — NOT torch's global default tensor device (which stays
        "cpu" even when a model trains on cuda/npu, and would silently route
        autocast to the wrong backend). "cpu" means AMP is disabled anyway.
        """
        if isinstance(self.device, list):
            return self.device[0].type
        return self.device.type

    def _send_model_to_given_device(self) -> None:
        if isinstance(self.model, torch.nn.DataParallel):
            # in this case, the model has been sent to multi-gpu previously,
            # and we have to turn the model from nn.DataParallel to nn.Module first
            self.model = self.model.module

        if isinstance(self.device, list):
            # parallely training on multiple devices
            self.model = torch.nn.DataParallel(self.model, device_ids=self.device)
            self.model = self.model.to(self.device[0])
            logger.info(f"Model has been allocated to the given multiple devices: {self.device}")
        else:
            self.model = self.model.to(self.device)

        # NPU: full-sequence fused RNNs (nn.GRU/LSTM/RNN) have no fp32 backward kernel on
        # Ascend (forward works), so fp32 training would fail asynchronously later.
        # Warn here once so users know to enable AMP or use the Cell-loop fallback layers.
        if (
            (isinstance(self.device, torch.device) and self.device.type == "npu")
            or (isinstance(self.device, list) and self.device[0].type == "npu")
        ) and contains_full_sequence_rnn(self.model):
            logger.warning(
                "‼️ The model contains full-sequence fused RNN layers (nn.GRU/LSTM/RNN). "
                "On Ascend NPU, their fp32 backward pass is not supported (forward works), "
                "so fp32 training will fail asynchronously (often surfacing in optimizer.step). "
                "Please enable AMP via ENABLE_AMP=1 and enable_amp=True, or use the "
                "device-adaptive unfused RNN layers. Prediction/inference in fp32 is not affected."
            )

    def _send_data_to_given_device(self, data) -> Iterable:
        if isinstance(self.device, (torch.device, list)):  # single device or parallely training on multiple devices
            if isinstance(self.device, list):
                data = (x.to(self.device[0]) for x in data)
            else:
                data = (x.to(self.device) for x in data)

        else:  # CPU
            data = (x.to("cpu") for x in data)

        return data

    def _save_log_into_tb_file(self, step: int, stage: str, loss_dict: dict) -> None:
        """Saving training logs into the tensorboard file specified by the given path `tb_file_saving_path`.

        Parameters
        ----------
        step :
            The current training step number.
            One step for one batch processing, so the number of steps means how many batches the model has processed.

        stage :
            The stage of the current operation, e.g. 'pretraining', 'training', 'validating'.

        loss_dict :
            A dictionary containing items to log, should have at least one item, and only items having its name
            including "loss" or "error" will be logged, e.g. {'imputation_loss': 0.05, "classification_error": 0.32}.

        """
        while len(loss_dict) > 0:
            (item_name, loss) = loss_dict.popitem()
            # save all items containing "loss" or "error" in the name
            # WDU: may enable customization keywords in the future
            if ("loss" in item_name) or ("error" in item_name):
                if isinstance(loss, torch.Tensor):
                    loss = loss.sum()
                self.summary_writer.add_scalar(f"{stage}/{item_name}", loss, step)

    def _auto_save_model_if_necessary(
        self,
        confirm_saving: bool = True,
        saving_name: str | None = None,
    ) -> None:
        """Automatically save the current model into a file if in need.

        Parameters
        ----------
        confirm_saving :
            One more condition to confirm saving the model.

        saving_name :
            The file name of the saved model.

        """
        if self.saving_path is not None and self.model_saving_strategy is not None:
            # under DDP every rank would write the same checkpoint path —
            # only rank 0 saves, all other ranks skip (their parameters are
            # kept identical by the synchronized training loop anyway)
            if ddp_is_initialized() and ddp_rank() != 0:
                return

            # construct the saving path
            name = self.__class__.__name__ if saving_name is None else saving_name
            saving_path = os.path.join(self.saving_path, name)

            if (
                self.model_saving_strategy == "all"
                or self.model_saving_strategy == "better"
                and confirm_saving
                or self.model_saving_strategy == "best"
                and confirm_saving
            ):
                self.save(saving_path)
            else:
                pass

    def _extra_tensors_to_save(self) -> dict:
        """Fitted tensors to store in the checkpoint, beyond the model weights.

        Models whose prediction depends on fitted state that is not part of
        ``model.state_dict()`` (for example, training representations used by a
        downstream classifier) override this to return that state as tensors,
        and override :meth:`_restore_extra_tensors` to restore it in
        :meth:`load`.
        """
        return {}

    def _restore_extra_tensors(self, extra_tensors: dict) -> None:
        """Restore fitted tensors saved by :meth:`_extra_tensors_to_save`.

        Parameters
        ----------
        extra_tensors :
            The extra tensors stored in the checkpoint. Checkpoints saved
            before a model started storing extra tensors simply lack its
            keys, so overrides should tolerate missing entries.
        """

    def _organize_content_to_save(self, *, frozen_prefix=None):
        model = (
            self.model.module
            if isinstance(self.model, (torch.nn.DataParallel, DistributedDataParallel))
            else self.model
        )
        state = model.state_dict()
        if frozen_prefix is not None:
            # Omit only explicitly frozen parameters of the external backbone.
            # Preserve trainable backbone weights, buffers, and unrelated modules.
            for name, parameter in model.named_parameters():
                if name.startswith(frozen_prefix) and not parameter.requires_grad:
                    state.pop(name, None)
        return {"model_state_dict": deepcopy(state)}

    def _artifact_metadata(self, state, user_metadata):
        from .utils.artifact_registry import model_task, pretrained_sources, resolve_restorer, restoration_limit

        model = (
            self.model.module
            if isinstance(self.model, (torch.nn.DataParallel, DistributedDataParallel))
            else self.model
        )
        name, task = self.__class__.__name__, model_task(type(self))
        omitted = sorted(set(model.state_dict()) - set(state))
        state_type = "partial" if omitted else "full"
        metadata = new_metadata(
            name=name,
            task=task,
            created_timestamp=self._artifact_created_timestamp,
            user_metadata=user_metadata,
        )
        constructor = getattr(self, "_artifact_constructor", None)
        registered_class, _, custom = resolve_restorer(task, name)
        limit = restoration_limit(task, name, registered_class, state_type, registered=custom)
        if constructor is not None:
            metadata["model"]["hyperparameters"] = deepcopy(constructor["config"])
            metadata["model"]["restoration"] = {
                "supported": registered_class is type(self) and limit is None and not constructor["unavailable"],
                "reason": "unsupported_constructor_values" if constructor["unavailable"] else limit,
                "unavailable_parameters": constructor["unavailable"],
            }
        if isinstance(model, torch.nn.Module):
            metadata["model"]["model_type"] = "neural_network"
            metadata["model"]["parameters"] = {
                "total": sum(p.numel() for p in model.parameters()),
                "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            }
        dependencies = self._artifact_external_dependencies()
        if dependencies is None and registered_class is type(self) and not custom:
            dependencies = pretrained_sources(model)
        metadata["state"].update(type=state_type, omitted_keys=omitted)
        metadata["state"]["external_dependencies"] = dependencies if omitted else []
        metadata["provenance"]["pretrained_backbones"] = dependencies
        attach_training(self, state, metadata)
        metadata["identity"]["parent_artifact_id"] = getattr(self, "_artifact_parent_id", None)
        return metadata

    def _artifact_external_dependencies(self):
        """Return pretrained sources identified by a model-specific loader."""
        return getattr(self, "_artifact_pretrained_sources", None)

    def save(
        self,
        saving_path: str,
        overwrite: bool = False,
        *,
        metadata: dict | None = None,
    ) -> None:
        """Save the model with current parameters to a disk file.

        A ``.pypots`` extension will be appended to the filename if it does not already have one.
        New files use safetensors with JSON metadata, not PyTorch pickle serialization.
        The extension is retained for compatibility with PyPOTS tooling.

        Parameters
        ----------
        saving_path :
            The given path to save the model. The directory will be created if it does not exist.

        overwrite :
            Whether to overwrite the model file if the path already exists.

        metadata :
            Optional user-defined JSON metadata, isolated from system metadata.

        """
        # split the saving dir and file name from the given path
        saving_dir, file_name = os.path.split(saving_path)
        # if parent dir is not given, save in the current dir
        saving_dir = "." if saving_dir == "" else saving_dir
        # add the suffix ".pypots" if not given
        if file_name.split(".")[-1] != "pypots":
            file_name += ".pypots"
        # rejoin the path for saving the model
        saving_path = os.path.join(saving_dir, file_name)

        if os.path.exists(saving_path):
            if overwrite:
                logger.warning(f"‼️ File {saving_path} exists. Argument `overwrite` is True. Overwriting now...")
            else:
                logger.error(
                    f"❌ File {saving_path} exists. Saving operation aborted. "
                    "Use the arg `overwrite=True` to force overwrite."
                )
                return

        try:
            create_dir_if_not_exist(saving_dir)
            content_to_save = self._organize_content_to_save()
            state = content_to_save["model_state_dict"]
            save_checkpoint(
                saving_path,
                {
                    "model_state_dict": state,
                    "extra_tensors": self._extra_tensors_to_save(),
                    "metadata": self._artifact_metadata(state, metadata),
                },
                overwrite=overwrite,
            )
            logger.info(f"Saved the model to {saving_path}")

        except Exception as e:
            raise RuntimeError(f'Failed to save the model to "{saving_path}" because of the below error! \n{e}') from e

    def load(self, path: str, *, trusted_legacy: bool = False) -> None:
        """Load the saved model from a disk file.

        Parameters
        ----------
        path :
            The local path to a disk file saving the trained model.

        trusted_legacy :
            Allow deserializing a legacy PyTorch checkpoint. Only set this for files whose provenance
            you have verified: legacy deserialization can execute code. Defaults to False.

        Notes
        -----
        New PyPOTS checkpoints use tensor-only safetensors with JSON metadata. To migrate a trusted
        older file, call ``load(path, trusted_legacy=True)``, then ``save(new_path)``.
        Do not load untrusted legacy checkpoints. A failed new-format load never falls back to pickle.

        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Model file {path} does not exist.")

        self._apply_checkpoint(load_checkpoint(path, trusted_legacy=trusted_legacy))
        logger.info(f"Model loaded successfully from {path}")

    def _apply_checkpoint(self, loaded_file):
        model = (
            self.model.module
            if isinstance(self.model, (torch.nn.DataParallel, DistributedDataParallel))
            else self.model
        )

        if not isinstance(loaded_file, dict) or loaded_file.get("metadata") is None:
            from .utils.released_models import check_released_file

            check_released_file(self, loaded_file)
        else:
            from .utils.released_models import check_window_normalization

            check_window_normalization(self, loaded_file["metadata"]["model"]["hyperparameters"])

        if isinstance(loaded_file, torch.nn.Module):  # trusted models saved by PyPOTS <0.13
            model.load_state_dict(loaded_file.state_dict())
            logger.warning("Legacy full-module checkpoint loaded. Re-save it in the new PyPOTS format.")
        else:
            if not isinstance(loaded_file, dict) or not isinstance(loaded_file.get("model_state_dict"), dict):
                raise refusal(
                    TypeError("Invalid PyPOTS checkpoint: expected model_state_dict."), "ARTIFACT_PAYLOAD_INVALID"
                )
            loaded_model_dict = loaded_file["model_state_dict"]
            current_model_dict = model.state_dict()
            metadata = loaded_file.get("metadata")
            if metadata is not None:
                missing = set(current_model_dict) - set(loaded_model_dict)
                declared = metadata["state"]
                if declared["type"] == "full" and missing:
                    raise refusal(
                        ValueError("Full checkpoint is missing model state keys."), "ARTIFACT_PAYLOAD_INVALID"
                    )
                if declared["type"] == "partial" and missing != set(declared["omitted_keys"]):
                    raise refusal(
                        ValueError("Partial checkpoint omissions do not match the model state."),
                        "ARTIFACT_PAYLOAD_INVALID",
                    )
                if declared["type"] == "unknown" and missing:
                    raise refusal(
                        ValueError("Checkpoint with unknown state completeness is missing model state keys."),
                        "ARTIFACT_PAYLOAD_INVALID",
                    )
                if missing:
                    from .utils.artifact_registry import pretrained_sources

                    current_sources = self._artifact_external_dependencies() or pretrained_sources(model) or []
                    for required in declared["external_dependencies"] or ():
                        if not any(
                            all(source.get(key) == value for key, value in required.items() if value is not None)
                            for source in current_sources
                        ):
                            raise refusal(
                                ValueError(f"Partial checkpoint requires external weights from {required}."),
                                "EXTERNAL_WEIGHTS_REQUIRED",
                                variant="environment",
                            )
                    logger.warning("Partial checkpoint: omitted weights remain in the supplied model instance.")
            # Keep support for intentionally partial LLM checkpoints, but validate all supplied
            # keys and shapes before modifying model parameters.
            hint = (
                ""
                if metadata is not None
                else f" The file is from PyPOTS 2.1 or earlier. If the settings agree and the file is complete, "
                f"{type(self).__name__} has changed since then and has to be trained again."
            )
            # Before metadata existed, only the pretrained backbones of GPT4TS and TimeLLM were left out on purpose.
            absent = [
                key
                for key in current_model_dict
                if metadata is None and key not in loaded_model_dict and "gpt2" not in key and "llm_model" not in key
            ]
            if absent:
                raise refusal(
                    ValueError(
                        f"The checkpoint lacks {len(absent)} of the model's weights, such as {absent[0]}.{hint}"
                    ),
                    "ARTIFACT_PAYLOAD_INVALID",
                )
            for key, tensor in loaded_model_dict.items():
                if key not in current_model_dict or not isinstance(tensor, torch.Tensor):
                    raise refusal(
                        ValueError(f"Invalid checkpoint state entry: {key}.{hint}"), "ARTIFACT_PAYLOAD_INVALID"
                    )
                if tensor.shape != current_model_dict[key].shape:
                    raise refusal(ValueError(f"Checkpoint shape mismatch for {key}.{hint}"), "ARTIFACT_PAYLOAD_INVALID")
            current_model_dict.update(loaded_model_dict)
            if hasattr(loaded_model_dict, "_metadata"):
                current_model_dict._metadata.update(loaded_model_dict._metadata)
            model.load_state_dict(current_model_dict)

            metadata = loaded_file.get("metadata") or {}
            saved_version = (
                metadata.get("environment", {})
                .get("software", {})
                .get("pypots", loaded_file.get("pypots_version", "unknown"))
            )
            from .version import __version__ as current_version

            if saved_version != "unknown" and saved_version != current_version:
                logger.warning(
                    f"‼️ Model was saved with PyPOTS {saved_version}, "
                    f"but you are loading it with PyPOTS {current_version}. "
                    f"This may cause compatibility issues."
                )

            saved_class = metadata.get("model", {}).get("name", loaded_file.get("model_class"))
            if saved_class and saved_class != self.__class__.__name__:
                logger.warning(
                    f"‼️ Model file was saved as '{saved_class}', but you are loading it as '{self.__class__.__name__}'."
                )

        # A legacy whole module holds no fitted tensors either, so those of an earlier fit must go.
        extra = loaded_file.get("extra_tensors") if isinstance(loaded_file, dict) else None
        self._restore_extra_tensors(extra or {})

        self._artifact_training = None
        self._artifact_parent_id = (
            (loaded_file.get("metadata") or {}).get("identity", {}).get("artifact_id")
            if isinstance(loaded_file, dict)
            else None
        )
        self.model.eval()  # set the model as eval status to freeze it.

    @abstractmethod
    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        """Train the classifier on the given data.

        Parameters
        ----------
        train_set :
            The dataset for model training, should be a dictionary including keys as 'X',
            or a path string locating a data file supported by PyPOTS (e.g. h5 file).
            If it is a dict, X should be array-like with shape [n_samples, n_steps, n_features],
            which is time-series data for training, can contain missing values, and y should be array-like of shape
            [n_samples], which is classification labels of X.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include keys as 'X' and 'y'.

        val_set :
            The dataset for model validating, should be a dictionary including keys as 'X',
            or a path string locating a data file supported by PyPOTS (e.g. h5 file).
            If it is a dict, X should be array-like with shape [n_samples, n_steps, n_features],
            which is time-series data for validating, can contain missing values, and y should be array-like of shape
            [n_samples], which is classification labels of X.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include keys as 'X' and 'y'.

        file_type :
            The type of the given file if train_set and val_set are path strings.

        """
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
    ) -> dict:
        """Make predictions for the input data with the trained model.

        Parameters
        ----------
        test_set :
            The dataset for model validating, should be a dictionary including keys as 'X',
            or a path string locating a data file supported by PyPOTS (e.g. h5 file).
            If it is a dict, X should be array-like with shape [n_samples, n_steps, n_features],
            which is time-series data for validating, can contain missing values, and y should be array-like of shape
            [n_samples], which is classification labels of X.
            If it is a path string, the path should point to a data file, e.g. a h5 file, which contains
            key-value pairs like a dict, and it has to include keys as 'X' and 'y'.

        file_type :
            The type of the given file if test_set is a path string.

        Returns
        -------
        result_dict :
            Prediction results in a Python Dictionary for the given samples.
            It should be a dictionary including keys as 'imputation', 'classification', 'clustering', and 'forecasting'.
            For sure, only the keys that relevant tasks are supported by the model will be returned.
        """
        raise NotImplementedError

    def to(self, device: str | torch.device) -> None:
        """Move the model to the given device.

        Parameters
        ----------
        device :
            The device to move the model to. It can be a string or a :class:`torch.device` object.

        """
        self._setup_device(device)
        self._send_model_to_given_device()
        # TODO: have to move the optimizer to the given device as well
        #  but we may have multi optimizers for a model, e.g. GANs, https://github.com/WenjieDu/PyPOTS/issues/599


for _name in _VERBOSITY_SCOPED:
    if callable(BaseModel.__dict__.get(_name)):
        setattr(BaseModel, _name, _scope_to_verbosity(BaseModel.__dict__[_name]))


class BaseNNModel(BaseModel):
    """The abstract class for all neural-network models.

    Parameters
    ----------
    batch_size :
        Size of the batch input into the model for one step.

    epochs :
        Training epochs, i.e. the maximum rounds of the model to be trained with.

    patience :
        The patience for the early-stopping mechanism. Given a positive integer, the training process will be
        stopped when the model does not perform better after that number of epochs.
        Leaving it default as None will disable the early-stopping.

    training_time_limit :
        The wall-clock limit for training, in seconds. The time is checked at the end of every epoch: once the limit
        is reached, training stops after that epoch and the best model so far is kept, like early stopping. A run
        can therefore exceed the limit by up to one epoch. Leaving it default as None disables the limit.

    training_loss:
        The customized loss function designed by users for training the model.
        If not given, the model will be trained with its own loss defined in its paper and fixed in the implementation.

    validation_metric:
        The customized metric function designed by users for validating the model.
        If not given, the model's training loss will be used as the validation metric to select the best model.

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

    enable_amp :
        Whether to enable automatic mixed precision (AMP), default as False.
        If the implemented model is based on LLMs that need large-scale operation and AMP, please set it as True.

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

    Attributes
    ---------
    best_model_dict : dict, default = None,
        A dictionary contains the trained model that achieves the best performance according to the loss defined,
        i.e. the lowest loss.

    best_loss : float, default = inf,
        The criteria to judge whether the model's performance is the best so far.
        Usually the lower, the better.

    best_epoch : int, default = -1,
        The epoch number when the best loss is got.

    Notes
    -----
    Optimizers are necessary for training deep-learning neural networks, but we don't put a parameter ``optimizer``
    here because some models (e.g. GANs) need more than one optimizer (e.g. one for generator, one for discriminator),
    and ``optimizer`` is ambiguous for them. Therefore, we leave optimizers as parameters for concrete model
    implementations, and you can pass any number of optimizers to your model when implementing it,
    :class:`pypots.clustering.crli.CRLI` for example.

    """

    def __init__(
        self,
        training_loss: Criterion | type,
        validation_metric: Criterion | type,
        batch_size: int,
        epochs: int,
        patience: int | None = None,
        training_time_limit: int | None = None,
        num_workers: int = 0,
        device: str | torch.device | list | None = None,
        enable_amp: bool = False,
        saving_path: str | None = None,
        model_saving_strategy: str | None = "best",
        verbose: bool = True,
        optuna_trial=None,
    ):
        super().__init__(
            device=device,
            enable_amp=enable_amp,
            saving_path=saving_path,
            model_saving_strategy=model_saving_strategy,
            verbose=verbose,
        )

        # check patience
        if patience is None:
            patience = -1  # early stopping on patience won't work if it is set as < 0
        else:
            assert patience <= epochs, (
                f"patience must be smaller than epochs which is {epochs}, but got patience={patience}"
            )

        # check training_loss and validation_metric
        training_loss_name, validation_metric_name = "default", "loss"  # default names for loss and metric
        # determine the training_loss and training_loss_name
        if not isinstance(training_loss, Criterion):  # if training_loss is a class, instantiate it
            training_loss = training_loss()
            assert isinstance(training_loss, Criterion)
        if training_loss.__class__.__name__ == "Criterion":
            # in this case, we may need self.training_loss.lower_better.
            # In addition, training_loss won't be invoked and the model will be trained with its own loss
            # defined in its paper and fixed in the implementation
            pass
        else:
            training_loss_name = training_loss.__class__.__name__
            logger.info(f"Using customized {training_loss_name} as the training loss function.")
        # determine the validation_metric and validation_metric_name
        if not isinstance(validation_metric, Criterion):  # if validation_metric is a class, instantiate it
            validation_metric = validation_metric()
            assert isinstance(validation_metric, Criterion)
        if validation_metric.__class__.__name__ == "Criterion":
            # in this case, we need self.validation_metric.lower_better in _train_model()
            # In addition, validation_metric won't be invoked and the model's training loss will be used as
            # the validation metric to select the best model
            pass
        else:
            validation_metric_name = validation_metric.__class__.__name__
            logger.info(f"Using customized {validation_metric_name} as the validation metric function.")

        # set up the hyperparameters
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.training_loss = training_loss
        self.training_loss_name = training_loss_name
        self.validation_metric = validation_metric
        self.validation_metric_name = validation_metric_name
        self.original_patience = patience
        if training_time_limit is not None and (type(training_time_limit) is not int or training_time_limit <= 0):
            raise refusal(
                ValueError(
                    f"training_time_limit must be a positive int (seconds) or None, got {training_time_limit!r}"
                ),
                "TRAINING_DECLARATION_INVALID",
                variant="correct",
                details={"field": "training_time_limit", "check": "positive_integer", "minimum": 1},
            )
        self.training_time_limit = training_time_limit
        self.training_time_exceeded = False
        self.num_workers = num_workers

        self.model = None
        self.num_params = None
        self.optimizer = None
        self.best_model_dict = None
        self.best_loss = float("inf")
        self.best_epoch = -1
        self.optuna_trial = optuna_trial

    def _print_model_size(self) -> None:
        """Print the number of trainable parameters in the initialized NN model."""
        self.num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            f"{self.__class__.__name__} initialized with the given hyperparameters, "
            f"the number of trainable parameters: {self.num_params:,}"
        )

    @abstractmethod
    def _assemble_input_for_training(self, data: list) -> dict:
        """Assemble the given data into a dictionary for training input.

        Parameters
        ----------
        data :
            Input data from dataloader, should be list.

        Returns
        -------
        dict,
            A python dictionary contains the input data for model training.
        """
        raise NotImplementedError

    @abstractmethod
    def _assemble_input_for_validating(self, data: list) -> dict:
        """Assemble the given data into a dictionary for validating input.

        Parameters
        ----------
        data :
            Data output from dataloader, should be list.

        Returns
        -------
        dict,
            A python dictionary contains the input data for model validating.
        """
        raise NotImplementedError

    @abstractmethod
    def _assemble_input_for_testing(self, data: list) -> dict:
        """Assemble the given data into a dictionary for testing input.

        Notes
        -----
        The processing functions of train/val/test stages are separated for the situation that the input of
        the three stages are different, and this situation usually happens when the Dataset/Dataloader classes
        used in the train/val/test stages are not the same, e.g. the training data and validating data in a
        classification task contains labels, but the testing data (from the production environment) generally
        doesn't have labels.

        Parameters
        ----------
        data :
            Data output from dataloader, should be list.

        Returns
        -------
        dict,
            A python dictionary contains the input data for model testing.
        """
        raise NotImplementedError

    @property
    def training_history(self) -> dict | None:
        """Epoch values of the latest training of this instance.

        The lists ``epoch``, ``training_loss`` and ``validation_metric`` have one item for each completed epoch.
        ``training_loss_name`` and ``validation_metric_name`` name the values, and ``best_epoch`` is the epoch of the
        selected model. An item is None if the value is not finite, or if there is no value for all ranks in
        distributed training. The history is not saved with the model, so it is None before training and after
        loading a model.
        """
        run = getattr(self, "_artifact_training", None)
        return None if run is None else training_history(run)

    def _training_record(self, train_loader, val_loader, *, lower_better=None, monitor=None, early_stopping=True):
        if lower_better is None:
            lower_better = self.validation_metric.lower_better if val_loader is not None else True
        # Backtests read this counter after fit; every loop opens a record, so it resets here for all of them.
        self._epochs_completed = 0
        return TrainingRecord(
            self, train_loader, val_loader, lower_better=lower_better, monitor=monitor, early_stopping=early_stopping
        )

    def _report_training_epoch(self, metric, epoch):
        if self.optuna_trial is not None:
            self.optuna_trial.report(metric, epoch)
            if self.optuna_trial.should_prune():
                import optuna

                raise optuna.TrialPruned()

    def _finish_training_epoch(
        self,
        record,
        epoch,
        train_loss,
        val_metric=None,
        *,
        improved=None,
        validation_results=None,
        saving_name=None,
        prune_before_save=False,
        require_finite=False,
    ):
        """Record a completed epoch, advance model selection and return whether to stop."""
        metric = train_loss if val_metric is None else val_metric
        metric = self._sync_epoch_loss_if_ddp(metric)
        if np.isnan(metric):
            logger.warning(f"‼️ Got NaN loss in epoch#{epoch}. This may lead to unexpected errors.")
        if require_finite and not np.isfinite(metric):
            raise ValueError("LIFTS joint training produced a non-finite loss.")

        if improved is None:
            improved = metric < self.best_loss if record.lower_better else metric > self.best_loss
        else:
            improved = improved(metric)
        if improved:
            self.best_loss = metric
            self.best_epoch = epoch
            self.best_model_dict = cpu_model_state(self.model)
            if record.early_stopping:
                self.patience = self.original_patience
        elif record.early_stopping:
            self.patience -= 1

        record.epoch(
            epoch,
            train_loss=train_loss,
            val_metric=val_metric,
            improved=improved,
            selection_value=metric,
            validation_results=validation_results,
        )
        if prune_before_save:
            self._report_training_epoch(metric, epoch)
        self._auto_save_model_if_necessary(
            confirm_saving=self.best_epoch == epoch and self.model_saving_strategy == "better",
            saving_name=saving_name
            or f"{self.__class__.__name__}_epoch{epoch}_{self.validation_metric_name}{metric:.4f}",
        )
        if not prune_before_save:
            self._report_training_epoch(metric, epoch)
        self._epochs_completed = epoch

        if record.early_stopping and self.patience == 0:
            logger.info("Exceeded the training patience. Terminating the training procedure...")
            record.stop("early_stopping")
            return True
        if self._training_time_is_up(record.started):
            self.training_time_exceeded = True
            logger.info(
                f"Reached the training time limit of {self.training_time_limit} seconds after epoch {epoch}. "
                "Terminating the training procedure and keeping the best model so far..."
            )
            record.stop("time_limit")
            return True
        return False

    def _pretrain(self, train_dataloader: DataLoader, record) -> None:
        """Run a stage before the training epochs, for the models that have one."""

    def _train_model(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader | None = None,
    ) -> None:
        # each training starts from the very beginning, so reset the loss and model dict here
        self.best_model_dict = None
        self.best_epoch = -1
        self.patience = self.original_patience
        lower_better = self.validation_metric.lower_better if val_dataloader is not None else True
        self.training_time_exceeded = False
        self.best_loss = float("inf") if lower_better else float("-inf")
        record = self._training_record(train_dataloader, val_dataloader, lower_better=lower_better)

        # Backtests set these hooks to report progress per epoch and to fail fast instead of recovering.
        epoch_callback = getattr(self, "_epoch_callback", None)
        try:
            with record:
                self._pretrain(train_dataloader, record)
                for epoch in range(1, self.epochs + 1):
                    if self._stop_before_backtest_epoch(record):
                        break
                    record.start_epoch()
                    if epoch_callback is not None:
                        epoch_callback(epoch)
                    mean_val_metric = None
                    self.model.train()
                    epoch_train_loss_collector = []
                    epoch_val_loss_collector = []
                    epoch_auc_batches = []
                    for idx, data in enumerate(train_dataloader):
                        inputs = self._assemble_input_for_training(data)

                        with autocast(self._autocast_device_type, enabled=self.amp_enabled):
                            self.optimizer.zero_grad()
                            results = self.model(inputs, calc_criterion=True)
                            loss = results["loss"].sum()
                            loss.backward()
                            self.optimizer.step()
                        epoch_train_loss_collector.append(loss.detach())

                        record.step(results)
                    self.optimizer.finish_epoch()
                    if val_dataloader is not None:
                        self.model.eval()
                        with torch.inference_mode():
                            for idx, data in enumerate(val_dataloader):
                                inputs = self._assemble_input_for_validating(data)

                                with autocast(self._autocast_device_type, enabled=self.amp_enabled):
                                    results = self.model(inputs, calc_criterion=True)

                                val_metric = results["metric"].sum()
                                epoch_val_loss_collector.append(val_metric.detach())
                                if isinstance(self.validation_metric, (PR_AUC, ROC_AUC)):
                                    epoch_auc_batches.append((results["classification_proba"], inputs["y"]))

                    training_losses, validation_losses = epoch_loss_values(
                        epoch_train_loss_collector, epoch_val_loss_collector
                    )
                    mean_train_loss = np.mean(training_losses)
                    if val_dataloader is not None:
                        mean_val_metric = np.mean(validation_losses)
                        # a batch with one class has no ROC or precision-recall curve: score the whole set instead
                        if any(
                            (y == self.validation_metric.pos_label).unique().numel() == 1 for _, y in epoch_auc_batches
                        ):
                            proba, y = (torch.cat(values) for values in zip(*epoch_auc_batches))
                            mean_val_metric = self.validation_metric(proba.log(), y).item()  # softmax(log p) is p

                        logger.info(
                            f"Epoch {epoch:03d} - "
                            f"training loss ({self.training_loss_name}): {mean_train_loss:.4f}, "
                            f"validation {self.validation_metric_name}: {mean_val_metric:.4f}"
                        )
                    else:
                        logger.info(
                            f"Epoch {epoch:03d} - training loss ({self.training_loss_name}): {mean_train_loss:.4f}"
                        )

                    if self._finish_training_epoch(
                        record,
                        epoch,
                        mean_train_loss,
                        mean_val_metric,
                        validation_results={self.validation_metric_name: mean_val_metric}
                        if val_dataloader is not None
                        else None,
                    ):
                        break

        except KeyboardInterrupt:  # preserve legacy recovery for interactive callers
            if getattr(self, "_raise_on_training_error", False):
                raise
            logger.warning("‼️ Training got interrupted by the user. Exist now ...")
        except Exception as e:
            if record.status == "pruned" or getattr(self, "_raise_on_training_error", False):
                raise
            logger.error(f"❌ Exception: {e}")
            if self.best_model_dict is None:  # if no best model, raise error
                raise RuntimeError(
                    "Training got interrupted. Model was not trained. Please investigate the error printed above."
                )
            else:
                logger.warning(
                    "Training got interrupted. Please investigate the error printed above.\n"
                    "Model got trained and will load the best checkpoint so far for testing.\n"
                    "If you don't want it, please try fit() again."
                )

        if not np.isfinite(self.best_loss) or self.best_model_dict is None:
            error = ValueError("Something is wrong. No finite best model was obtained after training.")
            if record.status == "completed":
                record.fail(error)
            raise error

        logger.info(f"Finished training. The best model is from epoch#{self.best_epoch}.")

    @abstractmethod
    def fit(
        self,
        train_set: dict | str,
        val_set: dict | str | None = None,
        file_type: str = "hdf5",
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    @torch.no_grad()
    def predict(
        self,
        test_set: dict | str,
        file_type: str = "hdf5",
    ) -> dict:
        raise NotImplementedError

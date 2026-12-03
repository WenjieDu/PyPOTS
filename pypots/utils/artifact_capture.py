"""Capture observed model construction and standard training lifecycle metadata."""

# License: BSD-3-Clause

import inspect
import math
from copy import deepcopy
from functools import wraps
from time import monotonic
from uuid import uuid4

import torch

from .artifact import TASKS, normalize_metadata, utc_timestamp
from .distributed import ddp_world_size

# Runtime settings, paths, free text and external objects must never become
# automatic restoration arguments. Only explicitly enumerated string-valued
# architecture settings are captured; arbitrary text remains user metadata.
RUNTIME_PARAMETERS = {
    "device",
    "saving_path",
    "verbose",
    "model_saving_strategy",
    "num_workers",
    "optuna_trial",
    "model_path",
    "allow_auto_download",
    "trusted_checkpoint",
}
_STRING_OPTIONS = {
    "activation",
    "aggregation",
    "decomp_method",
    "embed",
    "freq",
    "rnn_type",
    "rnn_cell_type",
    "cell_type",
    "individual",
    "moving_avg",
    "mode_select",
    "version",
    "padding_patch",
    "channel_independence",
    "normalization",
    "norm_type",
    "attn_type",
    "mask_mode",
    "mode_type",
    "point_estimator",
    "schedule",
    "target_strategy",
    "term",
    "transformer_type",
    "task_name",
}
COMPONENT_PARAMETERS = ("optimizer", "training_loss", "validation_metric", "G_optimizer", "D_optimizer")


def constructor_value(name, value):
    if value is None or type(value) in (bool, int, float):
        return normalize_metadata(value)
    if type(value) in (list, tuple):
        return [constructor_value(name, item) for item in value]
    if (
        name in _STRING_OPTIONS
        and type(value) is str
        and len(value) <= 64
        and value.replace("_", "").replace("-", "").isalnum()
    ):
        return value
    raise ValueError("Unsupported or potentially sensitive constructor value.")


def component_description(value):
    """Describe known built-in components without serializing arbitrary objects."""
    if value is None:
        return None
    cls = value if isinstance(value, type) else type(value)
    from .. import optim
    from ..nn.modules import loss
    from ..optim import lr_scheduler

    registered = (
        cls.__name__ in optim.__all__
        and getattr(optim, cls.__name__) is cls
        or cls.__name__ in lr_scheduler.__all__
        and getattr(lr_scheduler, cls.__name__) is cls
        or cls.__module__ == loss.__name__
        and getattr(loss, cls.__name__, None) is cls
    )
    if not registered:
        return {"name": None, "parameters": None, "supported": False}
    params = {}
    for name, param in inspect.signature(cls).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) or name in ("last_epoch", "verbose"):
            continue
        if isinstance(value, type):
            if param.default is param.empty:
                return {"name": cls.__name__, "parameters": None, "supported": False}
            item = param.default
        elif hasattr(value, name):
            item = getattr(value, name)
        else:
            return {"name": cls.__name__, "parameters": None, "supported": False}
        if name == "lr_scheduler":
            params[name] = component_description(item)
            if params[name] is not None and not params[name]["supported"]:
                return {"name": cls.__name__, "parameters": None, "supported": False}
        else:
            try:
                params[name] = constructor_value(name, item)
            except (ValueError, RecursionError):
                return {"name": cls.__name__, "parameters": None, "supported": False}
    return {"name": cls.__name__, "parameters": params, "supported": True}


def capture_constructor(cls, *, registered=False):
    """Capture the outermost concrete constructor before mutation."""
    parts = cls.__module__.split(".")
    if not registered and (
        len(parts) < 3 or parts[0] != "pypots" or parts[1] not in TASKS or "__init__" not in cls.__dict__
    ):
        return
    original = cls.__init__
    if getattr(original, "_pypots_constructor_capture", None) is cls:
        return
    signature = inspect.signature(original)

    @wraps(original)
    def initialize(self, *args, **kwargs):
        if type(self) is not cls:
            return original(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        config, unavailable = {}, []
        for name, value in bound.arguments.items():
            if name == "self" or name in RUNTIME_PARAMETERS:
                continue
            if name in COMPONENT_PARAMETERS:
                description = component_description(value)
                config[name] = description
                if description is not None and not description["supported"]:
                    unavailable.append(name)
                continue
            try:
                config[name] = normalize_metadata(value) if registered else constructor_value(name, value)
            except (ValueError, RecursionError):
                unavailable.append(name)
        original(self, *args, **kwargs)
        self._artifact_constructor = {"config": config, "unavailable": unavailable}

    initialize._pypots_constructor_capture = cls
    cls.__init__ = initialize


def _finite(value):
    return float(value) if math.isfinite(float(value)) else None


def begin_training(model, train_loader, val_loader, *, lower_better):
    """Record the standard loop's actual initial configuration."""
    device = model.device[0] if isinstance(model.device, list) else model.device
    ddp = isinstance(model.model, torch.nn.parallel.DistributedDataParallel)
    parallel = isinstance(model.model, torch.nn.DataParallel)
    patience = model.original_patience
    metadata = {
        "run_id": str(uuid4()),
        "started": utc_timestamp(),
        "finished": None,
        "monotonic_start": monotonic(),
        "config": {
            "max_epochs": model.epochs,
            "training_time_limit": model.training_time_limit,
            "batch_size": train_loader.batch_size,
            "random_seed": None,
            "optimizer": component_description(model.optimizer),
            "training_loss": component_description(model.training_loss),
            "validation_metric": component_description(model.validation_metric),
            "lr_scheduler": component_description(getattr(model.optimizer, "lr_scheduler", None)),
            "early_stopping": {
                "enabled": patience >= 0,
                "patience": patience if patience >= 0 else None,
                "min_delta": 0,
            },
            "amp_enabled": model.amp_enabled,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        },
        "execution": {
            "device_type": device.type,
            "distributed_strategy": "ddp" if ddp else "data_parallel" if parallel else "single",
            "world_size": ddp_world_size() if ddp else len(model.device) if parallel else 1,
            "precision": None,
        },
        "result": {
            "status": "in_progress",
            "stop_reason": None,
            "completed_epochs": 0,
            "global_step": 0,
            "duration_seconds": None,
        },
        "model_selection": {
            "monitor": {
                "split": "validation" if val_loader is not None else "training",
                "metric": model.validation_metric_name if val_loader is not None else model.training_loss_name,
                "mode": "min" if lower_better else "max",
            },
            "best_epoch": None,
            "best_metric_value": None,
        },
        "snapshot": None,
        "best_snapshot": None,
        "training_dataset": _dataset_count(train_loader),
        "validation_dataset": _dataset_count(val_loader),
    }
    torch_optimizer = getattr(model.optimizer, "torch_optimizer", None)
    if torch_optimizer is not None:
        metadata["config"]["initial_learning_rates"] = [_finite(group["lr"]) for group in torch_optimizer.param_groups]
    model._artifact_training = metadata


def _dataset_count(loader):
    if loader is None:
        return None
    try:
        return {"n_samples": len(loader.dataset)}
    except TypeError:
        return None


def observe_epoch(model, epoch, train_loss, val_metric, selection_value, improved):
    run = model._artifact_training
    run["result"]["completed_epochs"] = epoch
    # The existing DDP loop synchronizes the selection metric only.
    # Never represent other rank-local metrics as global.
    if run["execution"]["distributed_strategy"] == "ddp":
        if run["model_selection"]["monitor"]["split"] == "validation":
            train_loss, val_metric = None, selection_value
        else:
            train_loss, val_metric = selection_value, None
    snapshot = {
        "saved_epoch": epoch,
        "saving_strategy": model.model_saving_strategy,
        "is_best": bool(improved),
        "metrics": {
            "training_loss": _finite(train_loss) if train_loss is not None else None,
            "validation_metric": _finite(val_metric) if val_metric is not None else None,
            "selection_metric": _finite(selection_value),
        },
    }
    run["snapshot"] = snapshot
    if improved:
        run["best_snapshot"] = deepcopy(snapshot)
        run["model_selection"].update(best_epoch=epoch, best_metric_value=_finite(selection_value))


def finish_training(model, status, reason):
    run = model._artifact_training
    run["result"].update(status=status, stop_reason=reason, duration_seconds=monotonic() - run["monotonic_start"])
    run["finished"] = utc_timestamp()


def _matches_best(model, state):
    best = getattr(model, "best_model_dict", None)
    if not isinstance(best, dict):
        return False
    if isinstance(model.model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
        best = {key.removeprefix("module."): value for key, value in best.items()}
    core = (
        model.model.module
        if isinstance(model.model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel))
        else model.model
    )
    current = core.state_dict()
    # Check the entire current state, including omitted weights, before
    # attributing any saved subset to the best snapshot.
    return (
        bool(state)
        and set(current) == set(best)
        and all(
            key in best
            and value.shape == best[key].shape
            and value.dtype == best[key].dtype
            and torch.equal(value, best[key].to(value.device))
            for key, value in current.items()
        )
    )


def attach_training(model, state, metadata):
    run = getattr(model, "_artifact_training", None)
    if run is None:
        return
    for key in ("config", "execution", "result", "model_selection"):
        metadata["training"][key] = deepcopy(run[key])
    if run["result"]["status"] == "in_progress":
        metadata["training"]["result"]["duration_seconds"] = monotonic() - run["monotonic_start"]
        snapshot = run["snapshot"]
    else:
        snapshot = run["best_snapshot"] if _matches_best(model, state) else None
    metadata["training"]["snapshot"] = deepcopy(snapshot)
    metadata["identity"]["training_run_id"] = run["run_id"]
    metadata["provenance"]["training_started_timestamp"] = run["started"]
    metadata["provenance"]["training_finished_timestamp"] = run["finished"]
    for key in ("training_dataset", "validation_dataset"):
        metadata["data"][key] = run[key]

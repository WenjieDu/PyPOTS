"""Record training lifecycle and TensorBoard events."""

# License: BSD-3-Clause

import math
import time
from copy import deepcopy
from sys import modules
from uuid import uuid4

import torch

from . import random
from .artifact import utc_timestamp
from .artifact_capture import component_description
from .distributed import ddp_world_size


def _finite(value):
    return float(value) if math.isfinite(float(value)) else None


def _start_training(model, train_loader, val_loader, *, lower_better, monitor, early_stopping):
    device = model.device[0] if isinstance(model.device, list) else model.device
    ddp = isinstance(model.model, torch.nn.parallel.DistributedDataParallel)
    parallel = isinstance(model.model, torch.nn.DataParallel)
    patience = model.original_patience
    metadata = {
        "run_id": str(uuid4()),
        "started": utc_timestamp(),
        "finished": None,
        "monotonic_start": time.monotonic(),
        "config": {
            "max_epochs": model.epochs,
            "training_time_limit": model.training_time_limit,
            "batch_size": train_loader.batch_size,
            "random_seed": random._last_seed,
            "optimizer": component_description(model.optimizer),
            "training_loss": component_description(model.training_loss),
            "validation_metric": component_description(model.validation_metric),
            "lr_scheduler": component_description(getattr(model.optimizer, "lr_scheduler", None)),
            "early_stopping": {
                "enabled": early_stopping and patience >= 0,
                "patience": patience if early_stopping and patience >= 0 else None,
                "min_delta": 0,
            },
            "amp_enabled": model.amp_enabled,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        },
        "execution": {
            "device_type": device.type,
            "distributed_strategy": "ddp" if ddp else "data_parallel" if parallel else "single",
            "world_size": ddp_world_size() if ddp else max(1, len(model.model.device_ids)) if parallel else 1,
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
                "split": monitor[0],
                "metric": monitor[1],
                "mode": "min" if lower_better else "max",
            },
            "best_epoch": None,
            "best_metric_value": None,
        },
        "history": {
            "training_loss_name": model.training_loss_name,
            "validation_metric_name": model.validation_metric_name if val_loader is not None else None,
            "epoch": [],
            "training_loss": [],
            "validation_metric": [],
        },
        "snapshot": None,
        "best_snapshot": None,
        "training_dataset": _dataset_count(train_loader),
        "validation_dataset": _dataset_count(val_loader),
    }
    torch_optimizer = getattr(model.optimizer, "torch_optimizer", None)
    if torch_optimizer is not None:
        metadata["config"]["initial_learning_rates"] = [_finite(group["lr"]) for group in torch_optimizer.param_groups]
    return metadata


def _dataset_count(loader):
    if loader is None:
        return None
    try:
        return {"n_samples": len(loader.dataset)}
    except TypeError:
        return None


def _epoch_snapshot(model, run, epoch, train_loss, val_metric, selection_value, improved):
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
    run["history"]["epoch"].append(epoch)
    for key in ("training_loss", "validation_metric"):
        run["history"][key].append(snapshot["metrics"][key])
    run["snapshot"] = snapshot
    if improved:
        _select_snapshot(run, snapshot)


def _select_snapshot(run, snapshot):
    run["best_snapshot"] = deepcopy(snapshot)
    run["best_snapshot"]["is_best"] = True
    run["model_selection"].update(
        best_epoch=snapshot["saved_epoch"], best_metric_value=snapshot["metrics"]["selection_metric"]
    )


def training_history(run):
    """Copy the epoch values of a recorded run."""
    return {**deepcopy(run["history"]), "best_epoch": run["model_selection"]["best_epoch"]}


class TrainingRecord:
    """Track one fit and emit the legacy TensorBoard tags and counters."""

    def __init__(self, model, train_loader, val_loader, *, lower_better, monitor=None, early_stopping=True):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lower_better = lower_better
        self.monitor = monitor or (
            ("validation", model.validation_metric_name)
            if val_loader is not None
            else ("training", model.training_loss_name)
        )
        self.early_stopping = early_stopping
        self._phase = "training"
        self._pretraining_step = 0
        self._reason = "max_epochs"
        self._run = None

    def __enter__(self):
        self._run = _start_training(
            self.model,
            self.train_loader,
            self.val_loader,
            lower_better=self.lower_better,
            monitor=self.monitor,
            early_stopping=self.early_stopping,
        )
        self.model._artifact_training = self._run
        return self

    @property
    def started(self):
        return self._run["monotonic_start"]

    @property
    def snapshot(self):
        return self._run["snapshot"]

    @property
    def status(self):
        return self._run["result"]["status"] if self._run is not None else None

    def phase(self, name):
        if name == "training" and self._phase == "pretraining":
            self._run.update(started=utc_timestamp(), monotonic_start=time.monotonic())
        self._phase = name

    def start_epoch(self):
        self._run["snapshot"] = None

    def step(self, results):
        if self._phase == "training":
            self._run["result"]["global_step"] += 1
            step = self._run["result"]["global_step"]
        else:
            self._pretraining_step += 1
            step = self._pretraining_step
        if self.model.summary_writer is not None:
            self.model._save_log_into_tb_file(step, self._phase, dict(results))

    def epoch(self, epoch, *, train_loss, val_metric=None, improved, selection_value=None, validation_results=None):
        if selection_value is None:
            selection_value = train_loss if val_metric is None else val_metric
        _epoch_snapshot(self.model, self._run, epoch, train_loss, val_metric, selection_value, improved)
        if validation_results is not None and self.model.summary_writer is not None:
            self.model._save_log_into_tb_file(epoch, "validating", dict(validation_results))

    def select(self, snapshot):
        """Record the chosen fallback when a schedule ends before eligibility."""
        _select_snapshot(self._run, snapshot)

    def stop(self, reason):
        self._reason = reason

    def _finish(self, status, reason):
        self._run["result"].update(status=status, stop_reason=reason, duration_seconds=time.monotonic() - self.started)
        self._run["finished"] = utc_timestamp()

    def fail(self, error):
        self._run["result"]["exception"] = {"type": type(error).__name__, "message": str(error)}
        self._finish("failed", "exception")

    def __exit__(self, exc_type, error, traceback):
        try:
            if error is None:
                self._finish("completed", self._reason)
            elif isinstance(error, KeyboardInterrupt):
                self._finish("interrupted", "user_interrupt")
            elif isinstance(error, getattr(modules.get("optuna"), "TrialPruned", ())):
                self._finish("pruned", "trial_pruned")
            else:
                self.fail(error)
        finally:
            if self.model.summary_writer is not None:
                self.model.summary_writer.flush()


def cpu_model_state(model):
    """Copy a model's current state to CPU while preserving state-dict metadata."""
    state = model.state_dict()
    for key, value in state.items():
        state[key] = value.detach().to("cpu", copy=True) if isinstance(value, torch.Tensor) else deepcopy(value)
    if hasattr(state, "_metadata"):
        state._metadata = deepcopy(state._metadata)
    return state


def epoch_loss_values(*groups):
    """Transfer a group of detached batch losses together and keep NumPy's original reduction."""
    stacked = [torch.stack(group) if group and isinstance(group[0], torch.Tensor) else None for group in groups]
    tensors = [values.flatten() for values in stacked if values is not None]
    if not tensors:
        return groups

    import numpy as np

    host = np.asarray(torch.cat(tensors).cpu().tolist())
    values = []
    offset = 0
    for group, tensor in zip(groups, stacked, strict=True):
        if tensor is None:
            values.append(group)
        else:
            end = offset + tensor.numel()
            values.append(host[offset:end].reshape(tensor.shape))
            offset = end
    return values

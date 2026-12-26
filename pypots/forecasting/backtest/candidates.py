"""Build and measure forecasting candidates against real training windows."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import math
import random
from copy import deepcopy
from statistics import median
from time import perf_counter

import numpy as np
import torch

from ...cli.workflows.model_registry import (
    filter_model_kwargs,
    get_model_class,
    get_optimizer_class,
    instantiate_candidate,
)
from ...model_recommendation import recommend_hyperparams
from ...utils.devices import (
    check_device_availability,
    device_module,
    get_available_device_type,
    parse_device_string,
    supports_device,
)
from ...utils.random import set_random_seed
from ...utils.refusals import ineligible_model, refusal
from ..base import BaseNNForecaster

PROBE_BATCHES = 3


class IneligibleCandidate(ValueError):
    """The model cannot satisfy this forecasting protocol for the input."""


def training_device(value):
    """Validate a single device before sweeping candidates. None means an accelerator if there is one, else the CPU."""
    if value is None:
        return get_available_device_type()
    missing = False
    try:
        device = parse_device_string(value)
        if not supports_device(device.type):
            raise ValueError(f"Unsupported device {device}")
        try:
            check_device_availability(device.type)
            module = device_module(device.type)
        except (AssertionError, RuntimeError):
            missing = True
            raise
        if module is not None and device.index is not None and device.index >= module.device_count():
            missing = True
            raise ValueError(f"No such device {device}")
    except (AssertionError, RuntimeError, ValueError) as error:
        message = ValueError(f"{error} Use --device cpu or an available PyPOTS accelerator.")
        if missing:
            raise refusal(
                message, "TRAINING_DEVICE_MISSING", variant="choose", details={"device": str(value)[:64]}
            ) from error
        raise refusal(
            message, "TRAINING_DECLARATION_INVALID", variant="device", details={"field": "device", "check": "device"}
        ) from error
    return str(device)


def forecast_properties(data):
    """Derive the historical and future tensor dimensions."""
    X, future = data["X"], data["X_pred"]
    n_samples, n_steps, n_features = X.shape
    return {
        "n_samples": n_samples,
        "n_steps": n_steps,
        "n_features": n_features,
        "missing_rate": float(np.count_nonzero(np.isnan(X)) / X.size),
        "n_pred_steps": future.shape[1],
        "n_pred_features": future.shape[2],
    }


def forecast_config(name, properties):
    """Build a portable config and leave unknown required fields to constructor validation."""
    config = recommend_hyperparams("forecasting", name, **properties)
    for section in ("model", "training"):
        config[section] = {
            key: value
            for key, value in config[section].items()
            if not (isinstance(value, str) and value.startswith("<") and value.endswith(">"))
        }
    return config


def _candidate_model_class(name):
    model_class = get_model_class("forecasting", name)
    if not issubclass(model_class, BaseNNForecaster) or name == "LIFTS":
        raise ineligible_model(
            IneligibleCandidate,
            name,
            f"{name} does not support the required validation-based training and checkpoint selection. "
            "Use DLinear for a point-forecast candidate with validation checkpointing.",
        )

    if name == "CSDI":
        raise ineligible_model(
            IneligibleCandidate, name, "CSDI returns sampled forecasts. Use DLinear for a native point forecast."
        )
    return model_class


def build_candidate(name, config, data, device, seed, max_epochs=None):
    """Construct the configured model with an isolated seed and no implicit file writes."""
    model_class = _candidate_model_class(name)
    steps, features = data["X"].shape[1:]
    horizon, targets = data["X_pred"].shape[1:]

    params = dict(config["model"], **config["training"])
    params.pop("name", None)
    for key, actual in {
        "n_steps": steps,
        "n_features": features,
        "n_pred_steps": horizon,
        "n_pred_features": targets,
    }.items():
        if key in params and params[key] != actual:
            raise refusal(
                ValueError(
                    f"{key}={params[key]} conflicts with the prepared tensor size. Remove the override or set {key} to {actual}."
                ),
                "CANDIDATE_OVERRIDE_INVALID",
                variant="rerun",
                details={"field": "dimensions"},
            )
    for key in ("epochs", "batch_size"):
        if key in params and (type(params[key]) is not int or params[key] < 1):
            raise refusal(
                ValueError(f"{key} must be a positive integer. Fix the override."),
                "TRAINING_DECLARATION_INVALID",
                variant="correct",
                details={"field": "training_parameter", "check": "positive_integer", "minimum": 1},
            )
    patience = params.get("patience")
    if patience is not None and (type(patience) is not int or patience < 1):
        raise refusal(
            ValueError("patience must be a positive integer or null. Fix the override."),
            "TRAINING_DECLARATION_INVALID",
            variant="correct",
            details={"field": "patience", "check": "positive_integer", "minimum": 1},
        )
    if max_epochs is not None:
        configured = params.get("epochs", max_epochs)
        params["epochs"] = min(max_epochs, configured)
        if patience is not None and patience <= configured:
            params["patience"] = min(patience, params["epochs"])
    optimizer = params.pop("optimizer", None)
    if optimizer is not None:
        if not isinstance(optimizer, dict):
            raise refusal(
                ValueError("Set optimizer to a mapping with a name and constructor parameters."),
                "CONFIGURATION_INVALID",
                variant="correct",
                details={"field": "optimizer", "check": "mapping"},
            )
        optimizer = dict(optimizer)
        params["optimizer"] = get_optimizer_class(optimizer.pop("name", "Adam"))(**optimizer)
    params.update(device=device, saving_path=None, model_saving_strategy=None)
    set_random_seed(seed)
    return instantiate_candidate(model_class, filter_model_kwargs(model_class, params, strict=True))


def probe_candidate(model, train, val=None):
    """Extrapolate warmed steps on isolated copies, using validation if supplied."""
    started = perf_counter()
    module = device_module(model.device.type)
    devices = [] if module is None else [model.device]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices, device_type=model.device.type if devices else "cuda"):
            # Copy together so the cloned optimizer still refers to the cloned parameters.
            core, optimizer = deepcopy((model.model, model.optimizer))
            train_seconds = _probe_epoch(model, core, optimizer, train, training=True)
            val_seconds = _probe_epoch(model, core, optimizer, val, training=False) if val is not None else 0.0
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    return {
        "n_parameters": sum(parameter.numel() for parameter in model.model.parameters()),
        "seconds_per_epoch": train_seconds + val_seconds,
        "train_seconds_per_epoch": train_seconds,
        "validation_seconds_per_epoch": val_seconds,
        "probe_batches": PROBE_BATCHES,
        "probe_seconds": perf_counter() - started,
    }


def _probe_epoch(model, core, optimizer, data, *, training):
    count, batch_size = len(data["X"]), model.batch_size
    sample_count = min(count, min(PROBE_BATCHES + 1, max(1, count // batch_size)) * batch_size)
    indices = np.linspace(0, count - 1, num=sample_count, dtype=int)
    loader = model._forecast_dataloader({key: value[indices] for key, value in data.items()}, shuffle=training)
    core.train(training)
    assemble = model._assemble_input_for_training if training else model._assemble_input_for_validating
    timings = []
    for step in range(PROBE_BATCHES + 1):
        if step % len(loader) == 0:
            batches = iter(loader)
        started = perf_counter()
        inputs = assemble(next(batches))
        with torch.set_grad_enabled(training), torch.autocast(model._autocast_device_type, enabled=model.amp_enabled):
            if training:
                optimizer.zero_grad()
            result = _probe_forward(core, inputs)
            score = result["loss" if training else "metric"].sum()
            if training:
                score.backward()
                optimizer.step()
        scalar = score.item()
        timings.append(perf_counter() - started)
        forecast = result.get("forecasting")
        if not math.isfinite(scalar) or (forecast is not None and not torch.isfinite(forecast).all().item()):
            raise ValueError(
                "A probe batch produced a non-finite loss, validation metric, or forecast. "
                "Inspect training inputs and model overrides for non-finite values."
            )
    return median(timings[1:]) * math.ceil(count / batch_size)


def _probe_forward(core, inputs):
    expected = inputs["X_pred"].shape
    width = inputs["X"].shape[-1]
    try:
        result = core(inputs, calc_criterion=True)
    except (AssertionError, RuntimeError, ValueError):
        # Some criteria raise before returning a mismatched forecast.
        if width != expected[-1]:
            with torch.no_grad():
                _check_probe_shape(core(inputs).get("forecasting"), expected, width)
        raise
    _check_probe_shape(result.get("forecasting"), expected, width)
    return result


def _check_probe_shape(forecast, expected, input_width):
    if forecast is None or tuple(forecast.shape) == expected:
        return
    actual = tuple(forecast.shape)
    if actual[-1] == input_width and actual[-1] != expected[-1]:
        raise IneligibleCandidate(
            f"Forecasts every input feature (shape {actual}, expected {expected}). "
            "Try target-only inputs with backtest select --input_variants targets, or supply a target-only training H5 to recommend."
        )
    raise ValueError(
        f"Forecast shape {actual} does not match target shape {expected}. "
        "Inspect the prepared target horizon and feature count against the model's output."
    )

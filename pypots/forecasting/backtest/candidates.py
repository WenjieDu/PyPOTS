"""Build and measure forecasting candidates against real training windows."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import math
from copy import deepcopy
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from ...cli.utils import filter_model_kwargs, get_model_class, get_optimizer_class, instantiate_candidate
from ...data.dataset import BaseDataset
from ...model_recommendation import recommend_hyperparams
from ...utils.devices import check_device_availability, device_module, parse_device_string, supports_device
from ...utils.random import set_random_seed
from ..base import BaseNNForecaster


class IneligibleCandidate(ValueError):
    """The model cannot satisfy this forecasting protocol for the input."""


def forecasting_device(value):
    """Validate a single device before sweeping candidates."""
    try:
        device = parse_device_string(value)
        if not supports_device(device.type):
            raise ValueError(f"Unsupported device {device}")
        check_device_availability(device.type)
        module = device_module(device.type)
        if module is not None and device.index is not None and device.index >= module.device_count():
            raise ValueError(f"No such device {device}")
    except (AssertionError, RuntimeError, ValueError) as error:
        raise ValueError(f"{error} Use --device cpu or an available PyPOTS accelerator.") from error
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


def build_candidate(name, config, data, device, seed, max_epochs=None):
    """Construct the configured model with an isolated seed and no implicit file writes."""
    model_class = get_model_class("forecasting", name)
    if not issubclass(model_class, BaseNNForecaster) or name == "LIFTS":
        raise IneligibleCandidate(
            f"{name} does not support the required validation-based training and checkpoint selection."
        )

    if name == "CSDI":
        raise IneligibleCandidate("CSDI returns sampled forecasts. Choose a model with native point forecasts.")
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
            raise ValueError(f"{key}={params[key]} conflicts with the prepared tensor size {actual}. Fix the override.")
    for key in ("epochs", "batch_size"):
        if key in params and (type(params[key]) is not int or params[key] < 1):
            raise ValueError(f"{key} must be a positive integer. Fix the override.")
    patience = params.get("patience")
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("patience must be a positive integer or null. Fix the override.")
    if max_epochs is not None:
        configured = params.get("epochs", max_epochs)
        params["epochs"] = min(max_epochs, configured)
        if patience is not None and patience <= configured:
            params["patience"] = min(patience, params["epochs"])
    optimizer = params.pop("optimizer", None)
    if optimizer is not None:
        if not isinstance(optimizer, dict):
            raise ValueError("Set optimizer to a mapping with a name and constructor parameters.")
        optimizer = dict(optimizer)
        params["optimizer"] = get_optimizer_class(optimizer.pop("name", "Adam"))(**optimizer)
    params.update(device=device, saving_path=None, model_saving_strategy=None)
    set_random_seed(seed)
    return instantiate_candidate(model_class, filter_model_kwargs(model_class, params, strict=True))


def probe_candidate(model, data):
    """Extrapolate three warmed batch timings on an isolated copy of the training core."""
    count = len(data["X"])
    probe_data = {key: value[: model.batch_size] for key, value in data.items()}
    dataset = BaseDataset(probe_data, return_X_ori=False, return_X_pred=True, return_y=False)
    module = device_module(model.device.type)
    expected = probe_data["X_pred"].shape
    width = probe_data["X"].shape[-1]
    devices = [] if module is None else [model.device]
    timings = []
    with torch.random.fork_rng(devices=devices, device_type=model.device.type if devices else "cuda"):
        batch = next(iter(DataLoader(dataset, batch_size=model.batch_size)))
        inputs = model._assemble_input_for_training(batch)
        # A forward pass can change buffers and model-specific caches even without an optimizer step.
        core = deepcopy(model.model).train()
        for _ in range(4):
            core.zero_grad(set_to_none=True)
            if module is not None:
                module.synchronize(model.device)
            started = perf_counter()
            with torch.autocast(model._autocast_device_type, enabled=model.amp_enabled):
                try:
                    result = core(inputs, calc_criterion=True)
                except (AssertionError, RuntimeError, ValueError):
                    # Some training criteria raise before returning a mismatched forecast.
                    if width != expected[-1]:
                        with torch.no_grad():
                            forecast = core(inputs).get("forecasting")
                        _check_probe_shape(forecast, expected, width)
                    raise
                forecast = result.get("forecasting")
                _check_probe_shape(forecast, expected, width)
                loss = result["loss"].sum()
                loss.backward()
            if module is not None:
                module.synchronize(model.device)
            timings.append(perf_counter() - started)
            if not torch.isfinite(loss).item() or (forecast is not None and not torch.isfinite(forecast).all().item()):
                raise ValueError(
                    "The training batch produced a non-finite loss or forecast. Review the data and configuration."
                )
    timed = timings[1:]
    return {
        "n_parameters": sum(parameter.numel() for parameter in model.model.parameters()),
        "seconds_per_epoch": median(timed) * math.ceil(count / model.batch_size),
        "probe_batches": len(timed),
    }


def _check_probe_shape(forecast, expected, input_width):
    if forecast is None or tuple(forecast.shape) == expected:
        return
    actual = tuple(forecast.shape)
    if actual[-1] == input_width and actual[-1] != expected[-1]:
        raise IneligibleCandidate(
            f"Forecasts every input feature (shape {actual}, expected {expected}). Try target-only inputs."
        )
    raise ValueError(f"Forecast shape {actual} does not match target shape {expected}. Review the configuration.")

"""Validate training command inputs before a workflow consumes their fields."""

import math
import re

import click

from ..utils import tsa_cli_core as core
from ..utils.refusals import refusal
from .data_payloads import check_scaler, invalid, read
from .workflows.composition import json_record
from .workflows.configuration import load_config


def bad(field, message=None):
    raise refusal(
        click.ClickException(message or f"Invalid configuration field: {field}."),
        "CONFIGURATION_INVALID",
        variant="correct",
        details={"field": field, "check": "format"},
    )


def _text(value):
    return isinstance(value, str) and bool(value) and "\0" not in value and not re.search(r"[\ud800-\udfff]", value)


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _mapping(value, field):
    if not isinstance(value, dict) or not all(map(_text, value)):
        bad(field)
    return value


def _parameters(params, prefix):
    for key, value in _mapping(params, prefix).items():
        field = f"{prefix}.{key}"
        if (
            key
            in (
                "epochs",
                "batch_size",
                "patience",
                "num_workers",
                "n_steps",
                "n_features",
                "n_pred_steps",
                "n_pred_features",
                "n_classes",
                "n_layers",
                "d_model",
                "n_heads",
                "d_k",
                "d_v",
                "d_ffn",
                "n_clusters",
            )
            and type(value) is not int
            and not (key in ("patience", "n_pred_features", "d_model") and value is None)
        ):
            bad(field)
        if (
            key in ("name", "saving_path", "model_saving_strategy")
            and not _text(value)
            and (key == "name" or value is not None)
        ):
            bad(field)
        if key == "verbose" and type(value) is not bool:
            bad(field)
        if key in ("dropout", "attn_dropout", "lr", "weight_decay") and not _number(value):
            bad(field)
        if (
            key == "device"
            and value is not None
            and not (_text(value) or isinstance(value, list) and all(map(_text, value)))
        ):
            bad(field)


def require_model(task, name):
    if task is None:
        bad("task", "Specify task in the configuration or use --task.")
    if name is None:
        bad("model.name", "Specify model.name in the configuration or use --model.")


def config(path, command):
    read(path, "config", hidden=command == "predict")
    cfg = _mapping(load_config(path), "config")
    for key in ("task", "device"):
        if (
            key in cfg
            and cfg[key] is not None
            and not _text(cfg[key])
            and not (key == "device" and isinstance(cfg[key], list) and cfg[key] and all(map(_text, cfg[key])))
        ):
            bad(key)
    if command != "predict":
        if "seed" in cfg and type(cfg["seed"]) is not int and (cfg["seed"] is not None or command == "benchmark"):
            bad("seed")
        data = _mapping(cfg.get("data", {}), "data")
        for key in ("train_set", "val_set", "test_set"):
            if key in data and not _text(data[key]) and not (key == "val_set" and data[key] is None):
                bad("data." + key)
    if command == "benchmark":
        for key in ("output", "artifacts_dir"):
            if cfg.get(key) is not None and not _text(cfg[key]):
                bad(key)
        if "metrics" in cfg and (not isinstance(cfg["metrics"], list) or not all(map(_text, cfg["metrics"]))):
            bad("metrics")
    else:
        _parameters(cfg.get("model", {}), "model")
        training = cfg.get("training", {})
        _parameters(training, "training")
        if command != "predict" and training.get("optimizer") is not None:
            _parameters(training["optimizer"], "training.optimizer")
    if command == "hpo":
        tuner = _mapping(cfg.get("tuner", {}), "tuner")
        if "n_trials" in tuner and type(tuner["n_trials"]) is not int:
            bad("tuner.n_trials")
        if tuner.get("timeout") is not None and not _number(tuner["timeout"]):
            bad("tuner.timeout")
        if tuner.get("direction", "minimize") not in ("maximize", "minimize"):
            bad("tuner.direction")
        if "sampler" in tuner and not _text(tuner["sampler"]):
            bad("tuner.sampler")
        pruner = tuner.get("pruner")
        if isinstance(pruner, dict):
            _parameters(pruner, "tuner.pruner")
        elif pruner is not None and not _text(pruner):
            bad("tuner.pruner")
        for key, spec in _mapping(cfg.get("search_space", {}), "search_space").items():
            field = "search_space." + key
            kind = _mapping(spec, field).get("type")
            if kind == "categorical":
                choices = spec.get("choices")
                if (
                    not isinstance(choices, list)
                    or not choices
                    or any(v is not None and type(v) not in (str, bool) and not _number(v) for v in choices)
                    or any(isinstance(v, str) and re.search(r"[\ud800-\udfff]", v) for v in choices)
                ):
                    bad(field + ".choices")
            elif kind in ("int", "float"):
                for bound in ("low", "high", "step"):
                    if bound == "step" and bound not in spec:
                        continue
                    value = spec.get(bound)
                    if not _number(value) or (kind == "int" and type(value) is not int):
                        bad(field + "." + bound)
                if type(spec.get("log", False)) is not bool:
                    bad(field + ".log")
            else:
                raise refusal(
                    ValueError(
                        f"Invalid {field}.type. Remove those keys from search_space or use int, float or categorical."
                    ),
                    "CONFIGURATION_INVALID",
                    variant="correct",
                    details={"field": field + ".type", "check": "format"},
                )
    return cfg


def check_h5(path, *, dataset=False):
    import h5py
    import numpy as np

    from ..data.saving.h5 import bound_metadata, h5_read_refusal

    try:
        if dataset:
            read(path, hidden=True)
        bound_metadata(path)  # its binding refusals keep their established details; the checks below go further
        with h5py.File(path, "r") as f:
            if dataset and "X" not in f:
                invalid("X", "required")
            for key in ("pypots_binding", "task_state", "scaler_state", "feature_semantics", "target_features"):
                if key in f:
                    invalid(key)
            if "split_role" in f.attrs and not isinstance(f.attrs["split_role"], str):
                invalid("split_role")
            for key in ("input_sha256", "pypots_binding", "scaler_state", "task_state", "feature_semantics"):
                if key not in f.attrs:
                    continue
                raw = f.attrs[key]
                if not isinstance(raw, (str, bytes)):
                    invalid(key)
                if key == "input_sha256":
                    if not isinstance(raw, str) or not re.fullmatch("[0-9a-f]{64}", raw):
                        invalid(key, "binding")  # as the prediction binding check reports it
                    continue
                try:
                    state = json_record(raw)
                except (ValueError, RecursionError):
                    invalid(key)
                if not isinstance(state, dict):
                    invalid(key)
                if key == "scaler_state":
                    check_scaler(state)
                if key == "task_state" and state.get("scaler_state") is not None:
                    check_scaler(state["scaler_state"])
                if key == "pypots_binding":
                    for field in (
                        "registry_sha256",
                        "task_state_sha256",
                        "scaler_sha256",
                        "feature_semantics_sha256",
                        "source_sha256",
                    ):
                        digest = state.get(field)
                        if digest not in ("", None) and (
                            not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                        ):
                            invalid(key + "." + field)
                    for field in ("preprocessing", "task"):
                        if state.get(field) is not None and not isinstance(state[field], str):
                            invalid(key + "." + field)
                for name in ("version", "n_pred_steps"):
                    if name in state and state[name] is not None and type(state[name]) is not int:
                        invalid(key + "." + name)
                for name in ("feature_columns", "target_features", "input_features", "classes"):
                    values = state.get(name)
                    if values is not None and (
                        not isinstance(values, list)
                        or any(type(v) not in (int, str) or (name == "classes" and type(v) is not str) for v in values)
                        or len(set(values)) != len(values)
                    ):
                        invalid(key + "." + name)
            for name in (
                "X",
                "X_ori",
                "X_pred",
                "valid_mask",
                "X_pred_valid_mask",
                "indicating_mask",
                "y",
                "anomaly_y",
                "imputation",
                "forecasting",
                "classification",
                "classification_proba",
                "clustering",
                "anomaly_score",
                "anomaly_detection",
                "anomaly_valid_mask",
                "threshold",
            ):
                if name not in f:
                    continue
                item = f[name]
                if (
                    not isinstance(item, h5py.Dataset)
                    or item.shape is None
                    or (item.dtype.kind not in "biuf" and not (name == "y" and item.dtype.kind in "SUO"))
                ):
                    invalid(name)
                if "_type_" in item.attrs:
                    invalid(name + "._type_")
                if dataset and name == "X" and (item.ndim != 3 or not item.size):
                    invalid("X", "shape")
                if name in ("X_pred", "forecasting", "imputation", "X_ori") and (item.ndim != 3 or not item.size):
                    invalid(name, "shape")
                if name in ("X_ori", "valid_mask", "indicating_mask", "X_pred_valid_mask"):
                    target = "X_pred" if name == "X_pred_valid_mask" else "X"
                    if target in f and f[target].shape != item.shape:
                        invalid(name, "shape")
                if name == "X_pred" and "X" in f and (not f["X"].shape or item.shape[0] != f["X"].shape[0]):
                    invalid(name, "samples")
                if name.endswith("mask") and not np.isin(item[()], [0, 1]).all():
                    invalid(name)
                if name == "threshold" and item.ndim != 0:
                    invalid(name)
            digest = f.attrs.get("input_sha256")
        return digest
    except OSError as error:
        raise h5_read_refusal(click.ClickException(f"Cannot read H5 input {path}: {error}"), path, error) from error
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError) as error:
        if core.carries_contract(error):
            raise click.ClickException(str(error)) from error
        invalid("pypots_binding")


def check_model(path, trusted_legacy):
    from safetensors import SafetensorError

    from ..utils.checkpoint import LegacyCheckpointError
    from ..utils.model_artifact import inspect_model
    from .model import _identity

    try:
        metadata = inspect_model(path)
        _identity(metadata)
        params = metadata["model"]["hyperparameters"]
        if params is not None:
            _parameters(params, "model.hyperparameters")
    except LegacyCheckpointError:
        if not trusted_legacy:
            raise
    except (ValueError, TypeError, KeyError, SafetensorError) as error:
        if core.carries_contract(error):
            raise click.ClickException(str(error)) from error
        raise refusal(
            click.ClickException(f"Invalid model_path checkpoint: {error}"), "ARTIFACT_METADATA_INVALID"
        ) from error


def benchmark_fields(cfg):
    data = cfg.get("data", {})
    if not isinstance(cfg.get("models"), list) or not cfg["models"]:
        bad("models")
    for i, entry in enumerate(cfg["models"]):
        prefix = f"models[{i}]"
        if not _text(_mapping(entry, prefix).get("name")):
            bad(prefix + ".name")
        _parameters(entry.get("params", {}), prefix + ".params")
    for key in ("train_set", "test_set"):
        if key not in data:
            bad("data." + key)
    if not cfg.get("task"):
        bad("task")

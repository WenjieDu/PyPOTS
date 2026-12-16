"""Read training data, recommend configs, and validate forecasting candidates."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import os
from pathlib import Path

import click

from pypots.data.saving.h5 import _recorded_registry, h5_read_refusal
from pypots.utils.refusals import refusal

from ..agent_contract import _active
from ..model_payloads import config_writer
from .composition import json_record


def _dataset_refusal(error, check, *, field=None, bound=False):
    """Use the recorded binding only when ownership is established by the matching registry."""
    if bound:
        raise refusal(error, "PREDICTION_BINDING_MISMATCH", variant="recover", details={"field": field or check})
    details = {"check": check}
    if field is not None:
        details["field"] = field
    raise refusal(error, "DATASET_INVALID", variant="matching_dataset", details=details)


def _array_check(dataset, h5py):
    """Discriminate the existing disjunction without changing its acceptance predicate."""
    return "rank" if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 3 or not dataset.size else "dtype"


def _h5_read_refusal(data_path, error):
    """Distinguish bad format from an OS read failure without parsing h5py's message."""
    problem = click.BadParameter(
        f"could not open the training H5 file {data_path}: {error}. Check that the file is readable HDF5.",
        param_hint="--data",
    )
    raise h5_read_refusal(problem, data_path, error) from error


def _split_role(handle, data_path):
    role = handle.attrs.get("split_role", "train")
    if isinstance(role, bytes):
        try:
            role = role.decode()
        except UnicodeError:
            role = None
    if not isinstance(role, str) or not role.isprintable():
        _dataset_refusal(
            click.BadParameter("Invalid split_role.", param_hint="--data"),
            "split_role",
            bound=_recorded_registry(handle, data_path) is not None,
        )
    return role


def get_data_properties(data_path):
    """Extract dimensions and missingness from prepared training windows."""
    import h5py
    import numpy as np

    if os.path.splitext(data_path)[1].lower() not in (".h5", ".hdf5"):
        raise click.BadParameter("provide a prepared training H5 file (.h5 or .hdf5)", param_hint="--data")
    try:
        with h5py.File(data_path, "r") as handle:
            split_role = _split_role(handle, data_path)
            if split_role != "train":
                _dataset_refusal(
                    click.BadParameter(
                        f"training H5 required, got the {split_role} split. Set --data to the prepared train.h5.",
                        param_hint="--data",
                    ),
                    "split_role",
                    bound=_recorded_role_changed(handle, data_path, split_role),
                )
            dataset = handle.get("X")
            if (
                not isinstance(dataset, h5py.Dataset)
                or dataset.ndim != 3
                or not dataset.size
                or dataset.dtype.kind not in "biuf"
            ):
                _dataset_refusal(
                    click.BadParameter(
                        "training H5 must contain a nonempty numeric X array shaped (samples, steps, features)",
                        param_hint="--data",
                    ),
                    _array_check(dataset, h5py),
                    field="X",
                    bound=_recorded_registry(handle, data_path) is not None,
                )
            X = dataset[()]
            labels = handle.get("y")
            if "y" in handle:
                if (
                    not isinstance(labels, h5py.Dataset)
                    or not labels.size
                    or labels.shape not in ((len(X),), (len(X), 1))
                    or labels.dtype.kind not in "biuf"
                ):
                    _dataset_refusal(
                        click.BadParameter("Expected one numeric y label per training sample.", param_hint="--data"),
                        "dtype" if isinstance(labels, h5py.Dataset) and labels.dtype.kind not in "biuf" else "rank",
                        field="y",
                        bound=_recorded_registry(handle, data_path) is not None,
                    )
                y = np.asarray(labels[()])
                n_classes = int(np.unique(y[np.isfinite(y)]).size) or None
            else:
                n_classes = None
    except OSError as error:
        _h5_read_refusal(data_path, error)
    n_samples, n_steps, n_features = X.shape
    return {
        "n_samples": n_samples,
        "n_steps": n_steps,
        "n_features": n_features,
        "missing_rate": float(np.isnan(X).sum() / X.size),
        "n_classes": n_classes,
    }


# default model for each task
DEFAULT_MODELS = {
    "imputation": "SAITS",
    "classification": "TimesNet",
    "forecasting": "TEFN",
    "clustering": "CRLI",
    "anomaly_detection": "TimeMixer",
}


def recommend_configuration(task, model_name, data_path, n_steps, n_features, n_samples, n_classes, output_path):
    """Resolve features and persist a recommendation when requested."""
    from ...model_recommendation import recommend_hyperparams
    from ...utils.logging import logger
    from .model_registry import list_available_models

    # resolve model name
    if model_name is None:
        model_name = DEFAULT_MODELS.get(task, "SAITS")
        logger.info(f"No model specified. Using default for '{task}': {model_name}")

    if model_name not in list_available_models(task)[task]:
        raise click.BadParameter(f"Unknown model {model_name!r} for {task}.", param_hint="--model")

    # get data properties
    if data_path is not None:
        logger.info(f"Extracting data properties from {data_path}")
        props = get_data_properties(data_path)
        n_steps = props["n_steps"]
        n_features = props["n_features"]
        n_samples = props["n_samples"]
        missing_rate = props["missing_rate"]
        if props["n_classes"] is not None and n_classes is None:
            n_classes = props["n_classes"]
    else:
        if n_steps is None or n_features is None:
            raise click.UsageError("Provide a training H5 with --data or both --n_steps and --n_features.")
        if n_samples is None:
            n_samples = 1000  # assume medium size
        missing_rate = 0.1  # assume moderate missing rate

    logger.info(
        f"Data properties: n_samples={n_samples}, n_steps={n_steps}, "
        f"n_features={n_features}, missing_rate={missing_rate:.2%}"
    )

    # generate recommendations
    try:
        config = recommend_hyperparams(task, model_name, n_steps, n_features, n_samples, missing_rate, n_classes)
    except ValueError as error:
        raise click.BadParameter(str(error), param_hint="--model") from error

    if data_path is not None:
        bind_config_data(config, data_path)
    if output_path:
        save_config(config, output_path)

    return config, model_name, n_steps, n_features, n_samples, n_classes, missing_rate


def bind_config_data(config, data_path):
    training_path = Path(data_path).absolute()
    validation_path = training_path.with_name(f"val{training_path.suffix}")
    config["data"]["train_set"] = str(training_path)
    config["data"]["val_set"] = (
        str(validation_path) if validation_path != training_path and validation_path.is_file() else None
    )
    sibling = config["data"]["val_set"]
    if sibling and (response := _active.get()) is not None and sibling not in response.validation_files:
        response.validation_files.append(sibling)


def save_config(config, path):
    import yaml

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with config_writer(destination.open("w", encoding="utf-8"), config, path) as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)


def _recorded_forecast_binding(handle, data_path):
    registry = _recorded_registry(handle, data_path)
    return registry is not None and registry.task_type == "forecasting"


def _recorded_role_changed(handle, data_path, split_role):
    registry = _recorded_registry(handle, data_path)
    role = registry.split_info.get("role") if registry is not None else None
    return role is not None and role != split_role


def validate_forecasting_configs(data_path, model_name, models, output_path, output_dir, device):
    import h5py
    import numpy as np

    from ...forecasting.backtest.candidates import (
        IneligibleCandidate,
        build_candidate,
        forecast_config,
        forecast_properties,
        forecasting_device,
        probe_candidate,
    )
    from .model_registry import list_available_models

    device = forecasting_device(device)
    available = list_available_models("forecasting")["forecasting"]
    names = (
        available
        if models == "all"
        else (
            [name.strip() for name in models.split(",")]
            if models is not None
            else [model_name or DEFAULT_MODELS["forecasting"]]
        )
    )
    if len(names) != len(set(names)) or any(name not in available for name in names):
        raise click.UsageError(
            "Provide unique installed forecasting names from pypots-cli model list --task forecasting."
        )
    if Path(data_path).suffix.lower() not in (".h5", ".hdf5"):
        raise click.BadParameter("set --data to prepared forecasting train.h5 or train.hdf5", param_hint="--data")
    try:
        with h5py.File(data_path) as handle:
            split_role = _split_role(handle, data_path)
            if split_role != "train":
                _dataset_refusal(
                    click.BadParameter(
                        "set --data to train.h5 from pypots-cli data prepare",
                        param_hint="--data",
                    ),
                    "split_role",
                    bound=_recorded_role_changed(handle, data_path, split_role),
                )
            data = {}
            for key in ("X", "X_pred"):
                dataset = handle.get(key)
                if (
                    not isinstance(dataset, h5py.Dataset)
                    or dataset.ndim != 3
                    or not dataset.size
                    or dataset.dtype.kind not in "biuf"
                ):
                    _dataset_refusal(
                        click.BadParameter(
                            f"prepare a training H5 with nonempty numeric {key} shaped (samples, steps, features)",
                            param_hint="--data",
                        ),
                        _array_check(dataset, h5py),
                        field=key,
                        bound=_recorded_forecast_binding(handle, data_path),
                    )
                data[key] = dataset[()]
            if len(data["X"]) != len(data["X_pred"]):
                _dataset_refusal(
                    click.BadParameter(
                        "X and X_pred must have the same number of windows. Regenerate train.h5 with pypots-cli data prepare.",
                        param_hint="--data",
                    ),
                    "window_count",
                    bound=_recorded_forecast_binding(handle, data_path),
                )
            if "X_pred_valid_mask" in handle:
                mask = handle.get("X_pred_valid_mask")
                if (
                    not isinstance(mask, h5py.Dataset)
                    or mask.shape != data["X_pred"].shape
                    or mask.dtype.kind not in "biuf"
                    or not np.isin(valid := mask[()], (0, 1)).all()
                ):
                    _dataset_refusal(
                        click.BadParameter(
                            "invalid X_pred_valid_mask. Regenerate train.h5 with pypots-cli data prepare.",
                            param_hint="--data",
                        ),
                        "mask",
                        bound=_recorded_forecast_binding(handle, data_path),
                    )
                data["X_pred"] = np.where(valid, data["X_pred"], np.nan)
            try:
                task_state = json_record(handle.attrs.get("task_state", "{}"))
            except (TypeError, ValueError, RecursionError):
                _dataset_refusal(
                    click.BadParameter("Invalid task_state JSON.", param_hint="--data"),
                    "format",
                    field="task_state",
                    bound=_recorded_forecast_binding(handle, data_path),
                )
            horizon = data["X_pred"].shape[1]
            steps = task_state.get("n_pred_steps", horizon) if isinstance(task_state, dict) else None
            if type(steps) is not int or steps != horizon:
                field = "task state" if type(steps) is int else "task_state.n_pred_steps"
                error = click.BadParameter(
                    f"{field} does not match X_pred. Regenerate train.h5 with pypots-cli data prepare.",
                    param_hint="--data",
                )
                if _recorded_forecast_binding(handle, data_path):
                    raise refusal(
                        error,
                        "PREDICTION_BINDING_MISMATCH",
                        variant="recover",
                        details={"field": "horizon"},
                        message="The recorded task_state.n_pred_steps differs from X_pred.",
                    )
                raise refusal(
                    error,
                    "DATASET_INVALID",
                    variant="correct_input",
                    details={"check": "horizon"},
                    message="The supplied task_state.n_pred_steps differs from the X_pred horizon.",
                )
            targets = task_state.get("target_features")
            if targets is not None and (
                not isinstance(targets, list)
                or len(targets) != data["X_pred"].shape[-1]
                or not all(isinstance(name, str) and name for name in targets)
                or len(set(targets)) != len(targets)
            ):
                _dataset_refusal(
                    click.BadParameter(
                        "target_features do not match X_pred. Regenerate train.h5 with pypots-cli data prepare.",
                        param_hint="--data",
                    ),
                    "feature_width",
                    bound=_recorded_forecast_binding(handle, data_path),
                )
    except OSError as error:
        _h5_read_refusal(data_path, error)

    properties = forecast_properties(data)
    records = []
    for name in names:
        record = {"model": name}
        model = None
        phase = "configuration"
        try:
            config = forecast_config(name, properties)
            bind_config_data(config, data_path)
            config["device"] = device
            phase = "construction"
            model = build_candidate(name, config, data, device, seed=2024)
            phase = "forecasting probe"
            record.update(probe_candidate(model, data), status="ok")
        except Exception as error:  # noqa: BLE001 - isolate candidate configuration and probe failures
            record.update(
                status="ineligible" if isinstance(error, IneligibleCandidate) else "invalid_config",
                error_type=type(error).__name__,
                message=(
                    f"{name} failed during {phase}. Check the generated settings against the training dimensions."
                    if _active.get() is not None and not isinstance(error, IneligibleCandidate)
                    else str(error) or type(error).__name__
                ),
            )
        finally:
            del model
        if record["status"] == "ok":
            path = os.path.join(output_dir, f"{name}.yaml") if output_dir else output_path or None
            if path is not None:
                save_config(config, path)
            record.update(config=config, config_path=str(Path(path)) if path else None)
        records.append(record)
    return {"data_properties": dict(properties, target_features=targets), "device": device, "models": records}

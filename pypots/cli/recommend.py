"""
CLI command to recommend model hyperparameters based on data properties.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import os
import shlex
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import click

from .base import safe_print


def _get_data_properties(data_path):
    """Extract dimensions and missingness from prepared training windows."""
    import h5py
    import numpy as np

    if os.path.splitext(data_path)[1].lower() not in (".h5", ".hdf5"):
        raise click.BadParameter("provide a prepared training H5 file (.h5 or .hdf5)", param_hint="--data")
    try:
        with h5py.File(data_path, "r") as handle:
            split_role = handle.attrs.get("split_role", "train")
            if isinstance(split_role, bytes):
                split_role = split_role.decode()
            if split_role != "train":
                raise click.BadParameter(
                    f"training H5 required, got the {split_role} split. Set --data to the prepared train.h5.",
                    param_hint="--data",
                )
            dataset = handle.get("X")
            if (
                not isinstance(dataset, h5py.Dataset)
                or dataset.ndim != 3
                or not dataset.size
                or dataset.dtype.kind not in "biuf"
            ):
                raise click.BadParameter(
                    "training H5 must contain a nonempty numeric X array shaped (samples, steps, features)",
                    param_hint="--data",
                )
            X = dataset[()]
            labels = handle.get("y")
            if isinstance(labels, h5py.Dataset) and labels.dtype.kind in "biuf":
                y = np.asarray(labels[()])
                n_classes = int(np.unique(y[np.isfinite(y)]).size) or None
            else:
                n_classes = None
    except OSError as error:
        raise click.BadParameter(
            f"could not open the training H5 file {data_path}: {error}. Check that the file is readable HDF5.",
            param_hint="--data",
        ) from error
    n_samples, n_steps, n_features = X.shape
    return {
        "n_samples": n_samples,
        "n_steps": n_steps,
        "n_features": n_features,
        "missing_rate": float(np.isnan(X).sum() / X.size),
        "n_classes": n_classes,
    }


# default model for each task
_DEFAULT_MODELS = {
    "imputation": "SAITS",
    "classification": "TimesNet",
    "forecasting": "TEFN",
    "clustering": "CRLI",
    "anomaly_detection": "TimeMixer",
}


@click.command(name="recommend", help="Recommend model hyperparameters based on data properties")
@click.option(
    "--task",
    required=True,
    type=click.Choice(["imputation", "classification", "forecasting", "clustering", "anomaly_detection"]),
    help="Target task type",
)
@click.option(
    "--model", "model_name", default=None, type=str, help="Model name (default: recommended model for the task)"
)
@click.option("--models", help="Comma-separated forecasting model names, or all")
@click.option("--output_dir", type=click.Path(file_okay=False, path_type=Path), help="Directory for validated configs")
@click.option("--device", default="cpu", show_default=True, help="Device for forecasting configuration validation")
@click.option("--json", "json_output", is_flag=True, help="Emit a JSON summary")
@click.option(
    "--data",
    "data_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Prepared training data (.h5 or .hdf5)",
)
@click.option("--n_steps", type=click.IntRange(min=1), help="Training window length (without --data)")
@click.option("--n_features", type=click.IntRange(min=1), help="Number of model input features (without --data)")
@click.option("--n_samples", type=click.IntRange(min=1), help="Number of training samples (without --data)")
@click.option("--n_classes", type=click.IntRange(min=1), help="Number of classes for classification/clustering")
@click.option("--output", "output_path", default=None, type=str, help="Save recommended config to YAML file")
def recommend(
    task,
    model_name,
    models,
    data_path,
    n_steps,
    n_features,
    n_samples,
    n_classes,
    output_path,
    output_dir,
    device,
    json_output,
):
    """Recommend model hyperparameters based on data properties.

    Supply a prepared training H5 (--data) or model input dimensions (--n_steps, --n_features).
    Review any remaining placeholders in the generated config before training.
    """
    from ..model_recommendation import recommend_hyperparams
    from ..utils.logging import logger

    if (models is not None or output_dir is not None) and (
        task != "forecasting" or not data_path or models is None or output_dir is None or model_name or output_path
    ):
        raise click.UsageError("Use --task forecasting --data TRAIN.h5 --models NAMES --output_dir DIR together.")
    if data_path is not None and any(value is not None for value in (n_steps, n_features, n_samples)):
        raise click.UsageError("Use either --data or explicit --n_steps, --n_features and optional --n_samples.")
    if task == "forecasting" and data_path:
        try:
            with redirect_stdout(sys.stderr) if json_output else nullcontext():
                summary = _validate_forecasting(data_path, model_name, models, output_path, output_dir, device)
        except (OSError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        if json_output:
            click.echo(json.dumps(summary, allow_nan=False))
        else:
            for record in summary["models"]:
                safe_print(f"Recommended Configuration: {record['model']} for forecasting ({record['status']})")
                if record["status"] != "ok":
                    safe_print(record["message"])
                else:
                    safe_print(f"  {record['n_parameters']} parameters, {record['seconds_per_epoch']:.3f} s/epoch")
                    if record["config_path"]:
                        safe_print(f"  Config saved to: {record['config_path']}")
                    else:
                        safe_print(json.dumps(record["config"]))
                        safe_print("  To save this configuration, repeat the command with --output config.yaml.")
        return

    # resolve model name
    if model_name is None:
        model_name = _DEFAULT_MODELS.get(task, "SAITS")
        logger.info(f"No model specified. Using default for '{task}': {model_name}")

    # get data properties
    if data_path is not None:
        logger.info(f"Extracting data properties from {data_path}")
        props = _get_data_properties(data_path)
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
        _bind_config_data(config, data_path)
    if output_path:
        _save_config(config, Path(output_path))
    if json_output:
        click.echo(json.dumps(config, allow_nan=False))
        return

    safe_print(f"Recommended Configuration: {model_name} for {task}")
    classes = f", n_classes: {n_classes}" if n_classes else ""
    safe_print(
        f"  n_samples: {n_samples}, n_steps: {n_steps}, n_features: {n_features}, missing_rate: {missing_rate:.2%}{classes}"
    )
    safe_print("  Model: " + ", ".join(f"{key}: {value}" for key, value in config["model"].items() if key != "name"))
    safe_print("  Training: " + ", ".join(f"{key}: {value}" for key, value in config["training"].items()))

    if output_path:
        safe_print(f"\n  Config saved to: {output_path}")
        training_data = "" if data_path else " --train_set TRAIN.h5"
        safe_print(
            f"  After reviewing the config: pypots-cli train --config {shlex.quote(str(output_path))}{training_data}"
        )
    else:
        safe_print("  To save this configuration, repeat the command with --output config.yaml.")


def _bind_config_data(config, data_path):
    training_path = Path(data_path).absolute()
    validation_path = training_path.with_name(f"val{training_path.suffix}")
    config["data"]["train_set"] = str(training_path)
    config["data"]["val_set"] = (
        str(validation_path) if validation_path != training_path and validation_path.is_file() else None
    )


def _save_config(config, path):
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)


def _validate_forecasting(data_path, model_name, models, output_path, output_dir, device):
    import h5py
    import numpy as np

    from ..forecasting.backtest.candidates import (
        IneligibleCandidate,
        build_candidate,
        forecast_config,
        forecast_properties,
        forecasting_device,
        probe_candidate,
    )
    from .utils import list_available_models

    device = forecasting_device(device)
    available = list_available_models("forecasting")["forecasting"]
    names = (
        available
        if models == "all"
        else (
            [name.strip() for name in models.split(",")]
            if models is not None
            else [model_name or _DEFAULT_MODELS["forecasting"]]
        )
    )
    if len(names) != len(set(names)) or any(name not in available for name in names):
        raise click.UsageError(
            "Provide unique installed forecasting names from pypots-cli model list --task forecasting."
        )
    if Path(data_path).suffix.lower() not in (".h5", ".hdf5"):
        raise click.BadParameter("set --data to prepared forecasting train.h5 or train.hdf5", param_hint="--data")
    with h5py.File(data_path) as handle:
        if handle.attrs.get("split_role", "train") not in ("train", b"train"):
            raise click.BadParameter("set --data to train.h5 from pypots-cli data prepare", param_hint="--data")
        data = {}
        for key in ("X", "X_pred"):
            dataset = handle.get(key)
            if (
                not isinstance(dataset, h5py.Dataset)
                or dataset.ndim != 3
                or not dataset.size
                or dataset.dtype.kind not in "biuf"
            ):
                raise click.BadParameter(
                    f"prepare a training H5 with nonempty numeric {key} shaped (samples, steps, features)",
                    param_hint="--data",
                )
            data[key] = dataset[()]
        if len(data["X"]) != len(data["X_pred"]):
            raise click.BadParameter(
                "X and X_pred must have the same number of windows. Regenerate train.h5 with pypots-cli data prepare.",
                param_hint="--data",
            )
        if "X_pred_valid_mask" in handle:
            valid = handle["X_pred_valid_mask"][()]
            if valid.shape != data["X_pred"].shape or not np.isin(valid, (0, 1)).all():
                raise click.BadParameter(
                    "invalid X_pred_valid_mask. Regenerate train.h5 with pypots-cli data prepare.", param_hint="--data"
                )
            data["X_pred"] = np.where(valid, data["X_pred"], np.nan)
        task_state = json.loads(handle.attrs.get("task_state", "{}"))
        if (
            not isinstance(task_state, dict)
            or task_state.get("n_pred_steps", data["X_pred"].shape[1]) != data["X_pred"].shape[1]
        ):
            raise click.BadParameter(
                "task state does not match X_pred. Regenerate train.h5 with pypots-cli data prepare.",
                param_hint="--data",
            )
        targets = task_state.get("target_features")
        if targets is not None and (
            not isinstance(targets, list)
            or len(targets) != data["X_pred"].shape[-1]
            or not all(isinstance(name, str) and name for name in targets)
            or len(set(targets)) != len(targets)
        ):
            raise click.BadParameter(
                "target_features do not match X_pred. Regenerate train.h5 with pypots-cli data prepare.",
                param_hint="--data",
            )

    properties = forecast_properties(data)
    records = []
    for name in names:
        record = {"model": name}
        model = None
        try:
            config = forecast_config(name, properties)
            _bind_config_data(config, data_path)
            config["device"] = device
            model = build_candidate(name, config, data, device, seed=2024)
            record.update(probe_candidate(model, data), status="ok")
        except Exception as error:  # noqa: BLE001 - isolate candidate configuration and probe failures
            record.update(
                status="ineligible" if isinstance(error, IneligibleCandidate) else "invalid_config",
                error_type=type(error).__name__,
                message=str(error) or type(error).__name__,
            )
        finally:
            del model
        if record["status"] == "ok":
            path = output_dir / f"{name}.yaml" if output_dir else Path(output_path) if output_path else None
            if path is not None:
                _save_config(config, path)
            record.update(config=config, config_path=str(path) if path else None)
        records.append(record)
    return {"data_properties": dict(properties, target_features=targets), "device": device, "models": records}

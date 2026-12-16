"""CLI command to recommend model hyperparameters."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import json
import shlex
import sys
from contextlib import nullcontext, redirect_stdout

import click

from .agent_contract import machine_requested, publish
from .base import safe_print
from .model_payloads import recommendations
from .workflows.recommendation import (
    DEFAULT_MODELS,
    bind_config_data,
    get_data_properties,
    recommend_configuration,
    save_config,
    validate_forecasting_configs,
)

# Retain the original helper imports for existing callers.
_DEFAULT_MODELS = DEFAULT_MODELS
_bind_config_data = bind_config_data
_get_data_properties = get_data_properties
_save_config = save_config
_validate_forecasting = validate_forecasting_configs

__all__ = [
    "DEFAULT_MODELS",
    "_DEFAULT_MODELS",
    "_bind_config_data",
    "_get_data_properties",
    "_save_config",
    "bind_config_data",
    "get_data_properties",
    "recommend",
    "save_config",
]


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
@click.option("--output_dir", type=click.Path(file_okay=False), help="Directory for validated configs")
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

    json_output = json_output or machine_requested()
    if (models is not None or output_dir is not None) and (
        task != "forecasting" or not data_path or models is None or output_dir is None or model_name or output_path
    ):
        raise click.UsageError("Use --task forecasting --data TRAIN.h5 --models NAMES --output_dir DIR together.")
    if data_path is not None and any(value is not None for value in (n_steps, n_features, n_samples)):
        raise click.UsageError("Use either --data or explicit --n_steps, --n_features and optional --n_samples.")
    if task == "forecasting" and data_path:
        try:
            with redirect_stdout(sys.stderr) if json_output else nullcontext():
                summary = validate_forecasting_configs(data_path, model_name, models, output_path, output_dir, device)
        except (OSError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        if json_output:
            if machine_requested():
                publish(recommendations(task, summary, data_path))
            else:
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

    config, model_name, n_steps, n_features, n_samples, n_classes, missing_rate = recommend_configuration(
        task, model_name, data_path, n_steps, n_features, n_samples, n_classes, output_path
    )
    if json_output:
        if machine_requested():
            publish(recommendations(task, config, data_path))
        else:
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

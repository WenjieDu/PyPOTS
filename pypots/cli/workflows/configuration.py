"""Read and assemble training configurations."""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import inspect
import json
import os

from ...utils.refusals import refusal
from .model_registry import get_model_class, get_model_init_params


def load_config(path: str) -> dict:
    """Load a YAML or JSON configuration file.

    Parameters
    ----------
    path : str
        Path to the configuration file. Format is auto-detected by extension.

    Returns
    -------
    config : dict
        The parsed configuration dictionary.
    """
    assert os.path.exists(path), f"Configuration file not found: {path}"

    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8-sig") as f:
        if ext in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError:
                raise ImportError("PyYAML is required to load YAML config files. Install it with: pip install pyyaml")
            try:
                config = yaml.safe_load(f)
            except (yaml.YAMLError, UnicodeDecodeError) as error:
                raise refusal(
                    error, "CONFIGURATION_INVALID", variant="correct", details={"field": "config", "check": "decode"}
                )
        elif ext == ".json":
            try:
                config = json.load(f)
            except ValueError as error:  # also UnicodeDecodeError
                raise refusal(
                    error, "CONFIGURATION_INVALID", variant="correct", details={"field": "config", "check": "decode"}
                )
        else:
            raise ValueError(f"Unsupported config file format '{ext}'. Use .yaml, .yml, or .json.")
    if not isinstance(config, dict):
        raise refusal(
            ValueError(f"The configuration file {os.path.basename(path)} must hold a mapping of sections."),
            "CONFIGURATION_INVALID",
            variant="correct",
            details={"field": "config", "check": "mapping"},
        )
    return config


def merge_config_with_overrides(config: dict, overrides: dict) -> dict:
    """Merge CLI argument overrides into a config dictionary.
    CLI arguments take precedence over config file values. Only non-None values are merged.

    Parameters
    ----------
    config : dict
        Base configuration dictionary loaded from a file.
    overrides : dict
        Dictionary of CLI argument overrides.

    Returns
    -------
    config : dict
        The merged configuration dictionary.
    """
    for key, val in overrides.items():
        if val is not None:
            config[key] = val
    return config


def build_training_config(
    task, model_name, model_parameters, training_parameters, *, train_set, val_set, device="cpu", seed=2024
):
    """Compose a native CLI config from already selected training inputs.

    Parameters
    ----------
    task, model_name : str
        PyPOTS task and model names.
    model_parameters, training_parameters : dict
        Model architecture and training parameters.
    train_set, val_set : str or None
        Paths to prepared training and validation data.
    device : str
        Training device.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Configuration consumed by the native training CLI.
    """
    if "name" in model_parameters:
        raise ValueError("Specify the model name separately from its parameters")
    return {
        "task": task,
        "model": {"name": model_name, **model_parameters},
        "training": dict(training_parameters),
        "data": {"train_set": train_set, "val_set": val_set},
        "device": device,
        "seed": seed,
    }


def generate_model_config_template(task: str, model_name: str) -> dict:
    """Generate a YAML-serializable config template for a given model.

    Parameters
    ----------
    task : str
        The task type.
    model_name : str
        The model class name.

    Returns
    -------
    template : dict
        A configuration template dictionary.
    """
    params = get_model_init_params(task, model_name)
    signature = inspect.signature(get_model_class(task, model_name)).parameters

    model_params = {}
    training_params = {}
    training_keys = {
        "epochs",
        "batch_size",
        "patience",
        "optimizer",
        "num_workers",
        "saving_path",
        "model_saving_strategy",
        "verbose",
        "training_loss",
        "validation_metric",
    }

    for name, info in params.items():
        default_val = info.get("default", f"<{info.get('type', 'required')}>")

        # `train` reads the file back, so class and tuple defaults can't be written as their string representation
        default = signature[name].default
        if isinstance(default, type) and default is not inspect.Parameter.empty:
            if name != "optimizer":
                continue  # leave it out so the model uses its own default
            default_val = {"name": default.__name__}
        elif isinstance(default, tuple):
            default_val = list(default)

        if name in training_keys:
            training_params[name] = default_val
        else:
            model_params[name] = default_val

    template = build_training_config(
        task,
        model_name,
        model_params,
        training_params,
        train_set="<path_to_train_data.h5>",
        val_set="<path_to_val_data.h5>",
    )
    template["data"]["file_type"] = "hdf5"
    return template

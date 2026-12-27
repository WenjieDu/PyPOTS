"""
Adding CLI utilities here, including config loading and the model registry.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import inspect
import json
import os
import sys
from importlib import util
from types import ModuleType

from pypots.utils._model_registry import (
    OPTIMIZER_REGISTRY,
    SUPPORTED_TASKS,
    TASK_MODULES,
    get_model_class,
    get_optimizer_class,
    list_available_models,
)

__all__ = [
    "OPTIMIZER_REGISTRY",
    "SUPPORTED_TASKS",
    "TASK_MODULES",
    "generate_model_config_template",
    "get_model_class",
    "get_model_init_params",
    "get_optimizer_class",
    "list_available_models",
    "load_config",
    "load_package_from_path",
    "merge_config_with_overrides",
]


def load_package_from_path(pkg_path: str) -> ModuleType:
    """Load a package from a given path. Please refer to https://stackoverflow.com/a/50395128"""
    init_path = os.path.join(pkg_path, "__init__.py")
    assert os.path.exists(init_path)

    name = os.path.basename(pkg_path)
    spec = util.spec_from_file_location(name, init_path)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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
            config = yaml.safe_load(f)
        elif ext == ".json":
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format '{ext}'. Use .yaml, .yml, or .json.")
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


def get_model_init_params(task: str, model_name: str) -> dict:
    """Inspect a model class and return its __init__ parameters with defaults.

    Parameters
    ----------
    task : str
        The task type.
    model_name : str
        The model class name.

    Returns
    -------
    params : dict
        A dict mapping parameter names to their info (annotation, default).
    """
    model_class = get_model_class(task, model_name)
    sig = inspect.signature(model_class)
    params = {}
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        info = {}
        if param.annotation != inspect.Parameter.empty:
            info["type"] = str(param.annotation)
        if param.default != inspect.Parameter.empty:
            default = param.default
            # Convert non-serializable defaults to strings
            if default is None or isinstance(default, (int, float, str, bool, list, dict)):
                info["default"] = default
            else:
                info["default"] = str(default)
        params[name] = info
    return params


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
    signature = inspect.signature(get_model_class(task, model_name))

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
        default = signature.parameters[name].default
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

    template = {
        "task": task,
        "model": {
            "name": model_name,
            **model_params,
        },
        "training": training_params,
        "data": {
            "train_set": "<path_to_train_data.h5>",
            "val_set": "<path_to_val_data.h5>",
            "file_type": "hdf5",
        },
        "device": "cpu",
        "seed": 2024,
    }
    return template

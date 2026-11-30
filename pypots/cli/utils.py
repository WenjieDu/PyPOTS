"""
Adding CLI utilities here, including config loading and the model registry.
"""

# Created by Wenjie Du <wenjay.du@gmail.com>
# License: BSD-3-Clause

import inspect
import json
import os
import sys
from importlib import import_module, util
from types import ModuleType


def _get_logger():
    """Lazy-load the PyPOTS logger to avoid triggering heavy imports at module level."""
    from ..utils.logging import logger

    return logger


def resolve_criterion_params(params):
    """Resolve portable MAE/MSE criterion names without changing object callers."""
    result = dict(params)
    for key in ("training_loss", "validation_metric"):
        if isinstance(result.get(key), str):
            from ..nn.modules.loss import MAE, MSE

            if result[key] not in ("MAE", "MSE"):
                raise ValueError(f"Unsupported portable criterion: {result[key]}. Set {key} to MAE or MSE.")
            result[key] = {"MAE": MAE, "MSE": MSE}[result[key]]
    return result


def filter_model_kwargs(model_class, kwargs, *, strict=False):
    """Apply the constructor signature used by the CLI training workflows."""
    signature = inspect.signature(model_class.__init__)
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        return kwargs
    filtered = {key: value for key, value in kwargs.items() if key != "self" and key in signature.parameters}
    skipped = set(kwargs) - set(filtered)
    if skipped:
        if strict:
            raise ValueError(
                f"Unknown {model_class.__name__} constructor options: {', '.join(sorted(skipped))}. "
                "Remove these keys from the model or training configuration."
            )
        _get_logger().warning(f"Skipping parameters not accepted by {model_class.__name__}: {skipped}")
    return filtered


def instantiate_candidate(model_class, kwargs):
    """Construct a candidate with the portable criterion names used by the CLI."""
    return model_class(**resolve_criterion_params(kwargs))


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


# ---------------------------------------------------------------------------
# Supported tasks and their corresponding module paths
# ---------------------------------------------------------------------------

SUPPORTED_TASKS = [
    "imputation",
    "classification",
    "forecasting",
    "anomaly_detection",
    "clustering",
    "representation",
]

TASK_MODULES = {
    "imputation": "pypots.imputation",
    "classification": "pypots.classification",
    "forecasting": "pypots.forecasting",
    "anomaly_detection": "pypots.anomaly_detection",
    "clustering": "pypots.clustering",
    "representation": "pypots.representation",
}

# Optimizer name -> module path mapping
OPTIMIZER_REGISTRY = {
    "Adam": "pypots.optim.Adam",
    "AdamW": "pypots.optim.AdamW",
    "Adagrad": "pypots.optim.Adagrad",
    "Adadelta": "pypots.optim.Adadelta",
    "RMSprop": "pypots.optim.RMSprop",
    "SGD": "pypots.optim.SGD",
}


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


def get_model_class(task: str, model_name: str):
    """Lazily resolve a model class from a task name and model name.

    Parameters
    ----------
    task : str
        The task type, e.g. "imputation", "classification".
    model_name : str
        The model class name, e.g. "SAITS", "BRITS".

    Returns
    -------
    model_class : type
        The resolved model class.
    """
    assert task in SUPPORTED_TASKS, f"Unknown task '{task}'. Supported tasks: {SUPPORTED_TASKS}"
    module_path = TASK_MODULES[task]
    try:
        module = import_module(module_path)
    except ImportError as e:
        raise ImportError(f"Failed to import module '{module_path}'. Ensure PyPOTS is properly installed. Error: {e}")

    if not hasattr(module, model_name):
        available = list_available_models(task)
        raise ValueError(f"Model '{model_name}' not found in task '{task}'. Available models: {available}")
    return getattr(module, model_name)


def get_optimizer_class(optimizer_name: str):
    """Lazily resolve an optimizer class by name.

    Parameters
    ----------
    optimizer_name : str
        The optimizer class name, e.g. "Adam", "AdamW".

    Returns
    -------
    optimizer_class : type
        The resolved optimizer class.
    """
    assert optimizer_name in OPTIMIZER_REGISTRY, (
        f"Unknown optimizer '{optimizer_name}'. Supported optimizers: {list(OPTIMIZER_REGISTRY.keys())}"
    )
    module_path = OPTIMIZER_REGISTRY[optimizer_name].rsplit(".", 1)[0]
    class_name = OPTIMIZER_REGISTRY[optimizer_name].rsplit(".", 1)[1]
    module = import_module(module_path)
    return getattr(module, class_name)


_TASK_BASES = {  # BaseNN* classes do not inherit the plain task bases, so accept either
    "imputation": ("pypots.imputation.base", ("BaseImputer", "BaseNNImputer")),
    "classification": ("pypots.classification.base", ("BaseClassifier", "BaseNNClassifier")),
    "forecasting": ("pypots.forecasting.base", ("BaseForecaster", "BaseNNForecaster")),
    "anomaly_detection": ("pypots.anomaly_detection.base", ("BaseDetector", "BaseNNDetector")),
    "clustering": ("pypots.clustering.base", ("BaseClusterer", "BaseNNClusterer")),
    "representation": ("pypots.representation.base", ("BaseRepresentor", "BaseNNRepresentor")),
}


def load_user_model_class(reference: str, task: str | None):
    """Import a user-written model class named ``path/to/file.py:Class`` or ``package.module:Class``.

    This imports and runs the user's code, so the CLI calls it only for an explicit ``--model-class``. The class must
    subclass the task's PyPOTS base class, so it trains, predicts and saves through the standard machinery.
    """
    import hashlib
    from pathlib import Path

    import click

    if task not in SUPPORTED_TASKS:
        raise click.UsageError("--model-class requires --task or a task in --config")
    source, separator, name = reference.rpartition(":")
    if not separator or not source or not name.isidentifier():
        raise click.BadParameter("expected FILE.py:Class or package.module:Class", param_hint="--model-class")
    try:
        if source.endswith(".py"):
            path = Path(source).expanduser().resolve()
            module_name = "pypots_user_model_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
            spec = util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None or not path.is_file():
                raise ImportError(f"no Python file at {path}")
            module = util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        else:
            module = import_module(source)
    except (ImportError, OSError, SyntaxError) as error:
        raise click.ClickException(
            f"could not import {source!r} for --model-class: {error}. Check the source path, imports and syntax."
        ) from error
    model_class = getattr(module, name, None)
    base_module, base_names = _TASK_BASES[task]
    bases = tuple(getattr(import_module(base_module), base_name) for base_name in base_names)
    if not (inspect.isclass(model_class) and issubclass(model_class, bases)):
        raise click.ClickException(
            f"{reference} is not a class derived from {' or '.join(base_names)} for task {task!r}. "
            f"Set --model-class to an existing subclass for --task {task}."
        )
    _get_logger().warning(f"‼️ --model-class imports and runs user code from {source}")
    return model_class


def list_available_models(task: str | None = None) -> dict:
    """List available model names, optionally filtered by task.

    Parameters
    ----------
    task : str or None
        If provided, list only models for this task. Otherwise list all.

    Returns
    -------
    models : dict
        A dict mapping task names to lists of model names.
    """
    tasks_to_list = [task] if task else SUPPORTED_TASKS
    result = {}
    for t in tasks_to_list:
        assert t in SUPPORTED_TASKS, f"Unknown task '{t}'. Supported tasks: {SUPPORTED_TASKS}"
        module_path = TASK_MODULES[t]
        try:
            module = import_module(module_path)
            result[t] = list(getattr(module, "__all__", []))
        except ImportError:
            _get_logger().warning(f"Could not import module for task '{t}', skipping.")
            result[t] = []
    return result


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
        if name == "optimizer":
            # The CLI takes an optimizer mapping or leaves the constructor default in place.
            training_params[name] = None if "default" in info else {"name": "<optimizer name>"}
        elif name in training_keys:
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

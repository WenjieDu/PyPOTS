"""Model and optimizer names shared by the library and CLI."""

# License: BSD-3-Clause

from difflib import get_close_matches
from importlib import import_module

from .refusals import invalid_config, refusal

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


def check_constructor(model_class, kwargs, field="model"):
    """Report missing options before entering the constructor."""
    from inspect import signature

    try:
        signature(model_class).bind(**kwargs)
    except TypeError as error:
        raise invalid_config(field, f"Check {field} for {model_class.__name__}: {error}.") from error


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
    if task not in SUPPORTED_TASKS:
        raise invalid_config("task", f"Unknown task '{task}'. Supported tasks: {SUPPORTED_TASKS}")
    module_path = TASK_MODULES[task]
    try:
        module = import_module(module_path)
    except ImportError as e:
        raise ImportError(f"Failed to import module '{module_path}'. Ensure PyPOTS is properly installed. Error: {e}")

    available = list_available_models(task)
    if model_name not in available[task]:  # an attribute can also be the module of a model, such as "saits"
        names = {name.lower(): name for name in available[task]}
        closest = [names[match] for match in get_close_matches(model_name.lower(), names)]
        hint = f" Closest names: {', '.join(closest)}." if closest else ""
        raise refusal(
            ValueError(f"Model '{model_name}' not found in task '{task}'.{hint} Available models: {available}"),
            "MODEL_NAME_UNKNOWN",
            variant="correct",
        )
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
    if optimizer_name not in OPTIMIZER_REGISTRY:
        raise invalid_config(
            "training.optimizer.name",
            f"Unknown optimizer '{optimizer_name}'. Supported optimizers: {list(OPTIMIZER_REGISTRY)}",
        )
    module_path = OPTIMIZER_REGISTRY[optimizer_name].rsplit(".", 1)[0]
    class_name = OPTIMIZER_REGISTRY[optimizer_name].rsplit(".", 1)[1]
    module = import_module(module_path)
    return getattr(module, class_name)


def resolve_optimizer(config, field="training.optimizer"):
    """Return the optimizer class and the options that a configuration names."""
    if not isinstance(config, dict):
        raise invalid_config(field, f"Set {field} to a mapping with a name and constructor parameters.")
    options = {k: v for k, v in config.items() if k != "name"}
    optimizer_class = get_optimizer_class(config.get("name", "Adam"))
    check_constructor(optimizer_class, options, field)
    return optimizer_class, options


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
        if t not in SUPPORTED_TASKS:
            raise invalid_config("task", f"Unknown task '{t}'. Supported tasks: {SUPPORTED_TASKS}")
        module_path = TASK_MODULES[t]
        try:
            module = import_module(module_path)
            result[t] = list(getattr(module, "__all__", []))
        except ImportError:
            from pypots.utils.logging import logger

            logger.warning(f"Could not import module for task '{t}', skipping.")
            result[t] = []
    return result
